"""Binary storage for cached PDFs and cropped figures.

Everything else in the app is text in Mongo. Figures have to reach an <img> tag
and PDFs are ~1MB each, so they need somewhere else to live. Only the *key* is
stored in Mongo, never the bytes and never a URL — a presigned URL would expire
in the document.

Two backends behind one interface:

* ``local`` writes under ``blob_dir`` and needs no credentials, so a clean clone
  still runs. ``url_for`` returns a relative path this app serves itself.
* ``r2`` is Cloudflare R2, which speaks the S3 API — so it is the S3 SDK with a
  different endpoint, and the same code reaches MinIO or real S3 by changing one
  setting. ``url_for`` returns a presigned URL.

PDFs are never passed to ``url_for``. They are read server-side by the scan
pipeline and are deliberately not addressable from the browser: re-serving a
publisher's PDF from infrastructure we own is a different thing from caching it.
"""

import asyncio
import logging
import re
from pathlib import Path
from typing import Protocol

from app.config import get_settings

logger = logging.getLogger(__name__)

SAFE_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]*$")


class BlobStoreError(RuntimeError):
    pass


def validate_key(key: str) -> str:
    """Reject anything that could escape the storage root."""
    if not key or not SAFE_KEY.match(key) or ".." in key:
        raise BlobStoreError(f"unsafe blob key: {key!r}")
    return key


class BlobStore(Protocol):
    async def put(self, key: str, data: bytes, content_type: str) -> None: ...
    async def get(self, key: str) -> bytes: ...
    async def exists(self, key: str) -> bool: ...
    async def url_for(self, key: str, ttl: int | None = None) -> str: ...


class LocalBackend:
    """Filesystem storage, served back through the app's own blob route."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        path = (self.root / validate_key(key)).resolve()
        root = self.root.resolve()
        # Belt and braces: validate_key already rejects traversal.
        if not str(path).startswith(str(root)):
            raise BlobStoreError(f"key escapes the blob root: {key!r}")
        return path

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        path = self._path(key)

        def write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        await asyncio.to_thread(write)

    async def get(self, key: str) -> bytes:
        path = self._path(key)
        try:
            return await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError as exc:
            raise BlobStoreError(f"no such blob: {key}") from exc

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(self._path(key).is_file)

    async def url_for(self, key: str, ttl: int | None = None) -> str:
        return f"/api/blobs/{validate_key(key)}"


class R2Backend:
    """Cloudflare R2 over the S3 API.

    aioboto3 rather than boto3: every I/O path here is async, and a synchronous
    S3 call inside a request handler blocks the event loop that is streaming SSE
    to the browser.
    """

    def __init__(
        self,
        account_id: str,
        bucket: str,
        access_key_id: str,
        secret_access_key: str,
        default_ttl: int = 3600,
    ) -> None:
        if not all([account_id, bucket, access_key_id, secret_access_key]):
            raise BlobStoreError(
                "R2 backend needs r2_account_id, r2_bucket, r2_access_key_id and "
                "r2_secret_access_key"
            )
        self.bucket = bucket
        self.default_ttl = default_ttl
        self.endpoint = f"https://{account_id}.r2.cloudflarestorage.com"
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key

    def _client(self):
        import aioboto3
        from botocore.config import Config

        return aioboto3.Session().client(
            "s3",
            endpoint_url=self.endpoint,
            # R2 requires the literal "auto"; a real AWS region fails signing.
            region_name="auto",
            aws_access_key_id=self._access_key_id,
            aws_secret_access_key=self._secret_access_key,
            # Recent botocore attaches CRC32 checksums to every upload, which R2
            # rejects with an opaque 400. This is the usual first-run failure.
            config=Config(request_checksum_calculation="when_required"),
        )

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        async with self._client() as s3:
            await s3.put_object(
                Bucket=self.bucket,
                Key=validate_key(key),
                Body=data,
                ContentType=content_type,
            )

    async def get(self, key: str) -> bytes:
        async with self._client() as s3:
            try:
                response = await s3.get_object(Bucket=self.bucket, Key=validate_key(key))
            except Exception as exc:
                raise BlobStoreError(f"no such blob: {key}") from exc
            return await response["Body"].read()

    async def exists(self, key: str) -> bool:
        async with self._client() as s3:
            try:
                await s3.head_object(Bucket=self.bucket, Key=validate_key(key))
                return True
            except Exception:
                return False

    async def url_for(self, key: str, ttl: int | None = None) -> str:
        # The bucket stays private: R2 has no S3-style ACLs, so access is granted
        # per-request with a short-lived signature.
        async with self._client() as s3:
            return await s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": validate_key(key)},
                ExpiresIn=ttl or self.default_ttl,
            )


_store: BlobStore | None = None


def get_blob_store() -> BlobStore:
    global _store
    if _store is None:
        settings = get_settings()
        if settings.blob_backend == "r2":
            _store = R2Backend(
                account_id=settings.r2_account_id,
                bucket=settings.r2_bucket,
                access_key_id=settings.r2_access_key_id,
                secret_access_key=settings.r2_secret_access_key,
                default_ttl=settings.blob_url_ttl,
            )
        else:
            _store = LocalBackend(settings.blob_dir)
        logger.info("blob store: %s", type(_store).__name__)
    return _store


def reset_blob_store() -> None:
    """Tests swap backends between cases."""
    global _store
    _store = None


# ---- key helpers -------------------------------------------------------

def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "item"


def pdf_key(paper_id: str) -> str:
    return f"papers/{_slug(paper_id)}/source.pdf"


def figure_key(paper_id: str, label: str) -> str:
    return f"papers/{_slug(paper_id)}/{_slug(label)}.png"
