import pytest

from app import db as db_module


@pytest.fixture(autouse=True)
def fresh_mongo_client():
    """Motor binds its client to the running event loop.

    pytest-asyncio gives each test a new loop, so the cached client must be
    dropped between tests or the second test hits 'Event loop is closed'.
    """
    db_module._client = None
    yield
    if db_module._client is not None:
        db_module._client.close()
        db_module._client = None
