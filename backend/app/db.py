from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.config import get_settings

_client: AsyncIOMotorClient | None = None


def get_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncIOMotorClient(settings.mongodb_uri)
    return _client


def get_db() -> AsyncIOMotorDatabase:
    return get_client()[get_settings().mongodb_db]


async def init_indexes() -> None:
    db = get_db()
    await db.users.create_index("username", unique=True)
    # Lease locks (services/locks.py). Expired leases are taken over on acquire
    # regardless; the TTL index only keeps abandoned ones from piling up.
    await db.locks.create_index("expires_at", expireAfterSeconds=0)
    await db.chats.create_index([("username", 1), ("updated_at", -1)])
    await db.graph_versions.create_index(
        [("chat_id", 1), ("version", -1)], unique=True
    )
    # Reports are fetched by _id; this index is for listing what a user has
    # already scanned, newest first.
    await db.paper_reports.create_index([("created_at", -1)])


async def close_client() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None
