import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import close_client, get_client, init_indexes
from app.routers import (
    agent,
    attachments,
    chats,
    eval as eval_router,
    graphs,
    reports,
    settings as settings_router,
    users,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await init_indexes()
    except Exception as exc:  # pragma: no cover - startup diagnostics only
        logger.warning("Could not create Mongo indexes at startup: %s", exc)
    yield
    await close_client()


app = FastAPI(title="Literature Agent", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_settings().frontend_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(users.router)
app.include_router(chats.router)
app.include_router(graphs.router)
app.include_router(agent.router)
app.include_router(attachments.router)
app.include_router(reports.router)
app.include_router(settings_router.router)
app.include_router(eval_router.router)


@app.get("/healthz")
async def healthz() -> dict[str, object]:
    mongo_ok = True
    try:
        await get_client().admin.command("ping")
    except Exception:
        mongo_ok = False
    return {"status": "ok" if mongo_ok else "degraded", "mongo": mongo_ok}
