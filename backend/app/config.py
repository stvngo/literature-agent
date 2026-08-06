from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore"
    )

    anthropic_api_key: str = ""
    s2_api_key: str = ""

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "literature_agent"

    planner_model: str = "claude-opus-5"
    worker_model: str = "claude-haiku-4-5"

    max_nodes_broad: int = 50
    max_nodes_deep: int = 25

    # Minimum relevance a paper needs to survive the ranking cut.
    relevance_floor: float = 0.35
    # Concurrent enrichment calls to the worker model.
    enrich_concurrency: int = 8

    frontend_origin: str = "http://localhost:5173"


@lru_cache
def get_settings() -> Settings:
    return Settings()
