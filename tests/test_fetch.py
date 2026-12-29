import hashlib
import threading
from collections import Counter
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from doorwatch import paths
from doorwatch.io import cache
from doorwatch.io.fetch import USER_AGENT, fetch_all, fetch_one
from doorwatch.io.manifest import ClipSource, Zones

BODY = b"not really a video" * 100
DIGEST = hashlib.sha256(BODY).hexdigest()
# path -> (status, content type, extra bytes announced but never sent)
ROUTES = {
    "/ok.mp4": (200, "video/mp4", 0),
    "/blob": (200, "application/octet-stream", 0),
    "/forbidden.mp4": (403, "text/plain", 0),
    "/page.mp4": (200, "text/html; charset=utf-8", 0),
    "/short.mp4": (200, "video/mp4", 10),
    "/moved.mp4": (302, "video/mp4", 0),
}


class Server:
    def __init__(self) -> None:
        self.hits: Counter[str] = Counter()
        self.agents: list[str | None] = []
        self.url = ""


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    state = Server()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state.hits[self.path] += 1
            state.agents.append(self.headers["User-Agent"])
            status, content_type, missing = ROUTES[self.path]
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(BODY) + missing))
            if status == 302:
                self.send_header("Location", "/ok.mp4")
            self.end_headers()
            self.wfile.write(BODY)

        def log_message(self, *_: object) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{httpd.server_port}"
    yield state
    httpd.shutdown()
    httpd.server_close()


def _source(
    tmp_path: Path, download: str | None, clip_id: str = "a", sha256: str | None = None
) -> ClipSource:
    return ClipSource(
        id=clip_id,
        file=str(tmp_path / "raw" / f"{clip_id}.mp4"),
        page=None,
        download=download,
        licence="test",
        licence_checked=None,
        publish_ok=False,
        sha256=sha256,
        staged=True,
        camera="static",
        baked_overlay=False,
        use_range_s=None,
        zones=Zones(entry=None, lock=None),
    )


def _files(tmp_path: Path) -> list[str]:
    raw = tmp_path / "raw"
    return sorted(p.name for p in raw.iterdir()) if raw.exists() else []


@pytest.mark.parametrize("route", ["/ok.mp4", "/blob"])
def test_download_then_exists(server: Server, tmp_path: Path, route: str) -> None:
    src = _source(tmp_path, server.url + route)
    result = fetch_one(src)
    assert (result.status, result.http_status) == ("downloaded", 200)
    assert (result.n_bytes, result.sha256) == (len(BODY), DIGEST)
    assert Path(src.file).read_bytes() == BODY
    assert _files(tmp_path) == ["a.mp4"]
    assert server.agents == [USER_AGENT]
    again = fetch_one(src)
    assert (again.status, again.sha256, again.fetched_at) == ("exists", DIGEST, None)
    assert server.hits[route] == 1


@pytest.mark.parametrize(
    ("route", "status", "http_status"),
    [
        ("/forbidden.mp4", "refused", 403),
        ("/page.mp4", "refused", 200),
        ("/short.mp4", "error", 200),
    ],
)
def test_failures_leave_no_file(
    server: Server, tmp_path: Path, route: str, status: str, http_status: int
) -> None:
    result = fetch_one(_source(tmp_path, server.url + route))
    assert (result.status, result.http_status) == (status, http_status)
    assert server.hits[route] == 1
    assert _files(tmp_path) == []


def test_redirect_is_not_followed(server: Server, tmp_path: Path) -> None:
    result = fetch_one(_source(tmp_path, server.url + "/moved.mp4"))
    assert (result.status, result.http_status) == ("refused", 302)
    assert "/ok.mp4" in result.detail
    assert server.hits == {"/moved.mp4": 1}
    assert _files(tmp_path) == []


def test_sha_mismatch_keeps_the_file(server: Server, tmp_path: Path) -> None:
    src = _source(tmp_path, server.url + "/ok.mp4", sha256="0" * 64)
    for _ in range(2):  # fresh download, then the existing file
        result = fetch_one(src)
        assert (result.status, result.sha256) == ("sha_mismatch", DIGEST)
        assert "kept" in result.detail
    assert _files(tmp_path) == ["a.mp4"]
    assert server.hits["/ok.mp4"] == 1


def test_fetch_all_pauses_after_real_requests(server: Server, tmp_path: Path) -> None:
    existing = _source(tmp_path, server.url + "/ok.mp4", "have")
    Path(existing.file).parent.mkdir(parents=True)
    Path(existing.file).write_bytes(BODY)
    sources = [
        existing,
        _source(tmp_path, None, "none"),
        _source(tmp_path, server.url + "/ok.mp4", "good"),
        _source(tmp_path, server.url + "/forbidden.mp4", "bad"),
    ]
    pauses: list[float] = []
    results = fetch_all(sources, pause_s=1.5, sleep=pauses.append)
    assert [r.status for r in results] == ["exists", "no_url", "downloaded", "refused"]
    assert pauses == [1.5, 1.5]
    for result in results:
        written = cache.read_json(paths.cache_dir(result.clip_id) / "fetch.json")
        assert written == result.model_dump(mode="json")


def test_only_http_urls(tmp_path: Path) -> None:
    local = tmp_path / "secret.mp4"
    local.write_bytes(BODY)
    result = fetch_one(_source(tmp_path, local.as_uri()))
    assert (result.status, result.fetched_at) == ("error", None)
    assert _files(tmp_path) == []


def test_network_error(server: Server, tmp_path: Path) -> None:
    # Port 1 on the loopback interface has no listener.
    result = fetch_one(_source(tmp_path, "http://127.0.0.1:1/a.mp4"), timeout_s=5)
    assert (result.status, result.http_status) == ("error", None)
    assert _files(tmp_path) == []
