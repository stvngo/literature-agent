"""A process-wide async token bucket.

Semantic Scholar allows roughly 1 request/second on the shared unauthenticated
pool, and arXiv asks for 1 request per 3 seconds. Every call to those APIs goes
through one of these so bursts from parallel agent nodes can't trip 429s.
"""

import asyncio
import time


class RateLimiter:
    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()

    def relax(self, min_interval: float) -> None:
        """Loosen the interval (used when an API key raises the quota)."""
        self.min_interval = min(self.min_interval, min_interval)
