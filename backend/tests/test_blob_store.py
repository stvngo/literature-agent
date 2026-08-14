"""Local blob backend, key safety, and the key helpers."""

import pytest

from app.services import blob_store
from app.services.blob_store import BlobStoreError, LocalBackend, figure_key, pdf_key


@pytest.fixture
def store(tmp_path):
    blob_store.reset_blob_store()
    yield LocalBackend(str(tmp_path))
    blob_store.reset_blob_store()


async def test_round_trip(store):
    await store.put("papers/x/source.pdf", b"%PDF-1.4 hello", "application/pdf")
    assert await store.exists("papers/x/source.pdf")
    assert await store.get("papers/x/source.pdf") == b"%PDF-1.4 hello"


async def test_put_overwrites_so_rescans_do_not_accumulate(store):
    await store.put("papers/x/Figure_1.png", b"first", "image/png")
    await store.put("papers/x/Figure_1.png", b"second", "image/png")
    assert await store.get("papers/x/Figure_1.png") == b"second"


async def test_missing_blob_raises(store):
    assert not await store.exists("papers/x/nope.png")
    with pytest.raises(BlobStoreError):
        await store.get("papers/x/nope.png")


async def test_local_urls_are_served_by_this_app(store):
    assert await store.url_for("papers/x/Figure_1.png") == "/api/blobs/papers/x/Figure_1.png"


@pytest.mark.parametrize(
    "key", ["../secrets", "papers/../../etc/passwd", "", "/absolute", "a/../../b"]
)
async def test_traversal_keys_are_refused(store, key):
    with pytest.raises(BlobStoreError):
        await store.put(key, b"x", "text/plain")


async def test_keys_never_escape_the_root_even_when_nested(store, tmp_path):
    await store.put("papers/s2:abc/Figure_1.png", b"png", "image/png")
    written = list(tmp_path.rglob("*.png"))
    assert len(written) == 1
    assert str(written[0]).startswith(str(tmp_path))


def test_key_helpers_are_stable_and_filesystem_safe():
    # Paper ids carry prefixes like "s2:" and "arxiv:2201.11903".
    assert pdf_key("s2:1b6e810") == "papers/s2_1b6e810/source.pdf"
    assert figure_key("arxiv:2201.11903", "Figure 2") == (
        "papers/arxiv_2201.11903/Figure_2.png"
    )
    # Same inputs must produce the same key, so a re-scan overwrites.
    assert figure_key("s2:x", "Figure 1") == figure_key("s2:x", "Figure 1")


def test_backend_selection_follows_settings(monkeypatch):
    blob_store.reset_blob_store()
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("BLOB_BACKEND", "local")
    assert isinstance(blob_store.get_blob_store(), LocalBackend)
    blob_store.reset_blob_store()
    get_settings.cache_clear()


def test_r2_backend_refuses_incomplete_credentials():
    from app.services.blob_store import R2Backend

    with pytest.raises(BlobStoreError):
        R2Backend(account_id="acct", bucket="", access_key_id="k", secret_access_key="s")
