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

    # --- discovery, metadata resolution and ranking ---
    # Cached S2 records older than this are refetched: citation counts drift.
    paper_cache_max_age_days: int = 14
    # Citation snowballing: add up to this many papers that the candidates
    # themselves cite most often...
    snowball_top_k: int = 15
    # ...provided at least max(snowball_min_citing, snowball_min_fraction x
    # resolved candidates) of them cite it.
    snowball_min_citing: int = 3
    snowball_min_fraction: float = 0.10
    # OpenAlex works without a key on a small shared daily budget; a free key
    # gets its own. How many of the generated queries are also sent there.
    openalex_api_key: str = ""
    openalex_queries: int = 3
    # Upper bound on an expanded graph. Each expand gets the smaller of the
    # mode's cap and what is left under this.
    max_nodes_total: int = 100

    frontend_origin: str = "http://localhost:5173"

    # --- deep-scan reports ---
    report_model: str = "claude-opus-5"

    # Binary storage for cached PDFs and cropped figures. "local" needs no
    # credentials so the app still runs from a clean clone; "r2" is the same
    # S3 API pointed at Cloudflare.
    blob_backend: str = "local"
    blob_dir: str = "data/blobs"
    r2_account_id: str = ""
    r2_bucket: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    # Lifetime of a presigned figure URL, in seconds.
    blob_url_ttl: int = 3600


@lru_cache
def get_settings() -> Settings:
    return Settings()
