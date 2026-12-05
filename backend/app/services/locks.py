"""Mongo lease locks.

"One run per chat" and "one scan per paper" used to be in-memory
`asyncio.Lock`s, which hold only inside one process. A lease lives in the
`locks` collection instead, so the rule holds across workers:

    {_id: <key>, owner: <token>, expires_at: <utc datetime>}

- **acquire** inserts the document, or takes over one whose lease has expired.
  Both are single atomic operations, so two contenders cannot both win.
- **renew** pushes `expires_at` forward, but only while we are still the owner.
  A holder renews on a heartbeat for as long as its work is alive; a worker
  that dies simply stops renewing and its lease lapses within one TTL.
- **release** deletes the document, again only if we still own it, so a holder
  whose lease was taken over cannot delete its successor's.

A TTL index on `expires_at` (see `db.init_indexes`) sweeps abandoned leases.
It runs about once a minute, so correctness never depends on it: `acquire`
treats an expired-but-not-yet-swept lease as free.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from datetime import datetime, timedelta, timezone

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError

from app.config import get_settings

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Lease:
    """A held lock. Obtain one from `acquire`; never construct directly."""

    def __init__(
        self, db: AsyncIOMotorDatabase, key: str, owner: str, ttl: float
    ) -> None:
        self.db = db
        self.key = key
        self.owner = owner
        self.ttl = ttl
        self._heartbeat: asyncio.Task | None = None

    async def renew(self) -> bool:
        """Extend the lease. False means it was lost (expired and taken over)."""
        result = await self.db.locks.update_one(
            {"_id": self.key, "owner": self.owner},
            {"$set": {"expires_at": _now() + timedelta(seconds=self.ttl)}},
        )
        return result.matched_count == 1

    def start_heartbeat(self, interval: float | None = None) -> None:
        if self._heartbeat is None:
            self._heartbeat = asyncio.create_task(
                self._beat(interval if interval is not None else self.ttl / 3)
            )

    async def _beat(self, interval: float) -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                if not await self.renew():
                    # The work carries on, but another holder may now start:
                    # this only happens if the loop stalled for a whole TTL.
                    logger.warning("lease %s lost before release", self.key)
                    return
            except Exception:  # transient Mongo error: try again next beat
                logger.exception("could not renew lease %s", self.key)

    async def release(self) -> None:
        if self._heartbeat is not None:
            self._heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._heartbeat
            self._heartbeat = None
        try:
            await self.db.locks.delete_one({"_id": self.key, "owner": self.owner})
        except Exception:  # the lease will lapse on its own
            logger.exception("could not release lease %s", self.key)


async def acquire(
    db: AsyncIOMotorDatabase,
    key: str,
    *,
    owner: str | None = None,
    ttl: float | None = None,
) -> Lease | None:
    """Take the lock for `key`, or return None if someone else holds it."""
    owner = owner or uuid.uuid4().hex
    ttl = ttl if ttl is not None else get_settings().lock_ttl_seconds
    now = _now()
    expires_at = now + timedelta(seconds=ttl)

    try:
        await db.locks.insert_one(
            {"_id": key, "owner": owner, "expires_at": expires_at}
        )
        return Lease(db, key, owner, ttl)
    except DuplicateKeyError:
        pass

    # Held — but possibly by a holder that died. The filter on expires_at makes
    # the takeover atomic: once one contender moves the expiry forward, the
    # filter no longer matches for anyone else.
    taken = await db.locks.find_one_and_update(
        {"_id": key, "expires_at": {"$lte": now}},
        {"$set": {"owner": owner, "expires_at": expires_at}},
    )
    return Lease(db, key, owner, ttl) if taken else None


async def is_held(db: AsyncIOMotorDatabase, key: str) -> bool:
    return (
        await db.locks.find_one({"_id": key, "expires_at": {"$gt": _now()}})
        is not None
    )
