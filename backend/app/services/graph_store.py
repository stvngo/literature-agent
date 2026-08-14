"""Persistence for chats and versioned graphs.

Graph versions live in their own collection: a chat accumulating ~1MB graphs
would otherwise bloat every chat read. One doc per version gives O(1) fetch of a
single version, metadata-only version listing, and clean cascade delete.
"""

import uuid

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.schemas import (
    Attachment,
    Chat,
    ChatMessage,
    ChatSummary,
    GraphVersion,
    GraphVersionMeta,
    User,
    utcnow,
)

VERSION_META_PROJECTION = {
    "version": 1,
    "parent_version": 1,
    "change_type": 1,
    "created_at": 1,
    "topic": 1,
    "mode": 1,
    "stats": 1,
    "_id": 0,
}


# ---------- users ----------


async def upsert_user(db: AsyncIOMotorDatabase, username: str) -> User:
    username = username.strip()
    existing = await db.users.find_one({"username": username})
    if existing:
        return User(username=existing["username"], created_at=existing["created_at"])
    user = User(username=username)
    await db.users.insert_one(user.model_dump())
    return user


# ---------- chats ----------


async def create_chat(
    db: AsyncIOMotorDatabase, username: str, title: str | None = None
) -> Chat:
    chat = Chat(id=str(uuid.uuid4()), username=username, title=title or "New chat")
    await db.chats.insert_one({**chat.model_dump(), "_id": chat.id})
    return chat


async def list_chats(db: AsyncIOMotorDatabase, username: str) -> list[ChatSummary]:
    cursor = db.chats.find(
        {"username": username},
        {"id": 1, "title": 1, "created_at": 1, "updated_at": 1, "latest_version": 1},
    ).sort("updated_at", -1)
    return [ChatSummary(**doc) async for doc in cursor]


async def get_chat(db: AsyncIOMotorDatabase, chat_id: str) -> Chat | None:
    doc = await db.chats.find_one({"_id": chat_id})
    if not doc:
        return None
    doc.pop("_id", None)
    return Chat(**doc)


async def delete_chat(db: AsyncIOMotorDatabase, chat_id: str) -> bool:
    """Delete the chat and cascade-delete all of its graph versions."""
    result = await db.chats.delete_one({"_id": chat_id})
    await db.graph_versions.delete_many({"chat_id": chat_id})
    return result.deleted_count > 0


async def append_message(
    db: AsyncIOMotorDatabase, chat_id: str, message: ChatMessage
) -> None:
    await db.chats.update_one(
        {"_id": chat_id},
        {
            "$push": {"messages": message.model_dump()},
            "$set": {"updated_at": utcnow()},
        },
    )


async def set_chat_title(db: AsyncIOMotorDatabase, chat_id: str, title: str) -> None:
    await db.chats.update_one({"_id": chat_id}, {"$set": {"title": title[:120]}})


# ---------- graph versions ----------


async def next_version_number(db: AsyncIOMotorDatabase, chat_id: str) -> int:
    latest = await db.graph_versions.find_one(
        {"chat_id": chat_id}, {"version": 1}, sort=[("version", -1)]
    )
    return (latest["version"] + 1) if latest else 1


async def save_graph_version(
    db: AsyncIOMotorDatabase, graph: GraphVersion
) -> GraphVersion:
    await db.graph_versions.insert_one(graph.model_dump())
    await db.chats.update_one(
        {"_id": graph.chat_id},
        {"$set": {"latest_version": graph.version, "updated_at": utcnow()}},
    )
    return graph


async def get_latest_graph(
    db: AsyncIOMotorDatabase, chat_id: str
) -> GraphVersion | None:
    doc = await db.graph_versions.find_one(
        {"chat_id": chat_id}, sort=[("version", -1)]
    )
    if not doc:
        return None
    doc.pop("_id", None)
    return GraphVersion(**doc)


async def get_graph_version(
    db: AsyncIOMotorDatabase, chat_id: str, version: int
) -> GraphVersion | None:
    doc = await db.graph_versions.find_one({"chat_id": chat_id, "version": version})
    if not doc:
        return None
    doc.pop("_id", None)
    return GraphVersion(**doc)


async def list_graph_versions(
    db: AsyncIOMotorDatabase, chat_id: str
) -> list[GraphVersionMeta]:
    cursor = db.graph_versions.find({"chat_id": chat_id}, VERSION_META_PROJECTION).sort(
        "version", 1
    )
    return [GraphVersionMeta(**doc) async for doc in cursor]


async def add_attachment(
    db: AsyncIOMotorDatabase, chat_id: str, attachment: Attachment
) -> None:
    await db.chats.update_one(
        {"_id": chat_id},
        {
            "$push": {"attachments": attachment.model_dump()},
            "$set": {"updated_at": utcnow()},
        },
    )


async def list_attachments(db: AsyncIOMotorDatabase, chat_id: str) -> list[Attachment]:
    doc = await db.chats.find_one({"_id": chat_id}, {"attachments": 1})
    if not doc:
        return []
    return [Attachment(**a) for a in doc.get("attachments", [])]


async def delete_attachment(
    db: AsyncIOMotorDatabase, chat_id: str, attachment_id: str
) -> bool:
    result = await db.chats.update_one(
        {"_id": chat_id},
        {
            "$pull": {"attachments": {"id": attachment_id}},
            "$set": {"updated_at": utcnow()},
        },
    )
    return result.modified_count > 0
