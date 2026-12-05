"""Per-user settings: user overrides, then global overrides, then env defaults.

Synchronous: TestClient runs the app on its own loop (see test_sse_endpoint).
"""

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.routers.settings import SETTINGS_ID
from tests.test_sse_endpoint import run_db

USER = "settings_user"
OTHER = "settings_other"


@pytest.fixture
def clean_settings():
    ids = [SETTINGS_ID, f"user:{USER}", f"user:{OTHER}"]

    def wipe():
        run_db(lambda db: db.settings.delete_many({"_id": {"$in": ids}}))

    saved = run_db(lambda db: db.settings.find_one({"_id": SETTINGS_ID}))
    wipe()
    yield
    wipe()
    if saved:
        run_db(lambda db: db.settings.insert_one(saved))


def test_fallback_order_user_then_global_then_env(clean_settings):
    env = get_settings()
    with TestClient(app) as client:
        user_url = f"/api/users/{USER}/settings"

        # Nothing stored: env defaults everywhere.
        assert client.get(user_url).json() == {
            "planner_model": env.planner_model,
            "worker_model": env.worker_model,
            "max_nodes_broad": env.max_nodes_broad,
            "max_nodes_deep": env.max_nodes_deep,
        }

        # A global override reaches every user who hasn't overridden it.
        client.put("/api/settings", json={"max_nodes_broad": 40}).raise_for_status()
        assert client.get(user_url).json()["max_nodes_broad"] == 40

        # A user override wins for that field, for that user only; the other
        # fields keep inheriting.
        mine = client.put(user_url, json={"max_nodes_broad": 12}).json()
        assert mine["max_nodes_broad"] == 12
        assert mine["max_nodes_deep"] == env.max_nodes_deep
        assert client.get(f"/api/users/{OTHER}/settings").json()["max_nodes_broad"] == 40
        assert client.get("/api/settings").json()["max_nodes_broad"] == 40

        # A later global change still flows through to un-overridden fields.
        client.put("/api/settings", json={"planner_model": "global-planner"})
        mine = client.get(user_url).json()
        assert (mine["planner_model"], mine["max_nodes_broad"]) == ("global-planner", 12)

        # Resetting drops back to the global layer.
        assert client.delete(user_url).json()["max_nodes_broad"] == 40

        # A full payload (the old PUT shape) is still accepted; junk is not.
        full = {
            "planner_model": "p",
            "worker_model": "w",
            "max_nodes_broad": 30,
            "max_nodes_deep": 10,
        }
        assert client.put("/api/settings", json=full).json() == full
        assert client.put(user_url, json={"max_nodes_deep": 0}).status_code == 422


def test_a_run_uses_the_chat_owners_settings(clean_settings, monkeypatch):
    from app.services import graph_store

    captured: dict = {}

    class CapturingAgent:
        async def ainvoke(self, state, config=None):
            captured.update(config["configurable"]["settings"])
            return {"assistant_reply": "ok", "graph_version": None}

    monkeypatch.setattr("app.routers.agent.get_agent", lambda: CapturingAgent())
    chat = run_db(lambda db: graph_store.create_chat(db, USER, "settings run"))
    try:
        with TestClient(app) as client:
            client.put("/api/settings", json={"max_nodes_deep": 9})
            client.put(f"/api/users/{USER}/settings", json={"max_nodes_broad": 7})
            client.post(f"/api/chats/{chat.id}/messages", json={"content": "go"})
        assert captured["max_nodes_broad"] == 7
        assert captured["max_nodes_deep"] == 9
    finally:
        run_db(lambda db: graph_store.delete_chat(db, chat.id))
