"""`doorwatch fetch` (spec 7.3): one plain GET per file, one at a time, never retried or forced."""

import hashlib
import http.client
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from doorwatch import __version__, paths
from doorwatch.io import cache
from doorwatch.io.manifest import ClipSource

log = logging.getLogger(__name__)

USER_AGENT = f"doorwatch/{__version__} (one GET per file)"
_CHUNK = 1 << 20

Status = Literal["downloaded", "exists", "no_url", "refused", "error", "sha_mismatch"]


class FetchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    status: Status
    http_status: int | None = None
    n_bytes: int | None = None
    sha256: str | None = None
    path: str
    detail: str = ""
    fetched_at: str | None = None  # set only when a request was actually made


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """One fetch is exactly one GET: a 3xx surfaces as an `HTTPError` instead of being followed."""

    def redirect_request(self, *args: object) -> None:
        return None


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verified(src: ClipSource, target: Path, status: Status, **fields: object) -> FetchResult:
    """Result for a file that is on disk, checked against the manifest's sha256."""
    digest = sha256_file(target)
    detail = ""
    if src.sha256 and src.sha256.lower() != digest:
        status = "sha_mismatch"
        detail = f"manifest sha256 is {src.sha256}; the file was kept"
    return FetchResult(
        clip_id=src.id,
        status=status,
        n_bytes=target.stat().st_size,
        sha256=digest,
        path=src.file,
        detail=detail,
        **fields,
    )


def _download(src: ClipSource, url: str, target: Path, timeout_s: float) -> FetchResult:
    fetched_at = datetime.now(UTC).isoformat()

    def failed(status: Status, detail: str, http_status: int | None = None) -> FetchResult:
        return FetchResult(
            clip_id=src.id,
            status=status,
            http_status=http_status,
            path=src.file,
            detail=detail,
            fetched_at=fetched_at,
        )

    part = target.with_name(target.name + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(request, timeout=timeout_s) as response:
            content_type = response.headers.get_content_type()
            if not (
                content_type.startswith("video/") or content_type == "application/octet-stream"
            ):
                return failed("refused", f"content type {content_type}", response.status)
            declared = response.headers.get("Content-Length")
            paths.ensure_dir(target.parent)
            with part.open("wb") as handle:
                while chunk := response.read(_CHUNK):
                    handle.write(chunk)
            # A chunked read returns quietly when the connection drops early.
            if declared is not None and part.stat().st_size != int(declared):
                detail = f"got {part.stat().st_size} of {declared} bytes"
                return failed("error", detail, response.status)
            http_status = response.status
        part.replace(target)
    except urllib.error.HTTPError as exc:
        exc.close()
        detail = f"HTTP {exc.code} {exc.reason}"
        if 300 <= exc.code < 400:
            detail += f", Location: {exc.headers.get('Location')}"
        return failed("refused", detail, exc.code)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        return failed("error", f"{type(exc).__name__}: {exc}")
    finally:
        part.unlink(missing_ok=True)
    return _verified(src, target, "downloaded", http_status=http_status, fetched_at=fetched_at)


def fetch_one(src: ClipSource, *, timeout_s: float = 60.0) -> FetchResult:
    target = paths.resolve(src.file)
    if target.is_file():
        return _verified(src, target, "exists")
    if not src.download:
        return FetchResult(clip_id=src.id, status="no_url", path=src.file)
    if urllib.parse.urlsplit(src.download).scheme.lower() not in ("http", "https"):
        detail = f"only http and https URLs are accepted: {src.download}"
        return FetchResult(clip_id=src.id, status="error", path=src.file, detail=detail)
    return _download(src, src.download, target, timeout_s)


def fetch_all(
    sources: Iterable[ClipSource],
    *,
    pause_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[FetchResult]:
    results: list[FetchResult] = []
    for src in sources:
        result = fetch_one(src)
        log.info("%s: %s %s", src.id, result.status, result.detail)
        cache.write_json(paths.cache_dir(src.id) / "fetch.json", result)
        results.append(result)
        if result.fetched_at is not None:
            sleep(pause_s)
    return results
