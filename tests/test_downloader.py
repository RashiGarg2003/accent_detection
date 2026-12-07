import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from accent_agent.errors import DownloadError
from accent_agent.security import ValidatedURL
from accent_agent.tools import downloader


def serve(routes):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            status, headers, body = routes[self.path]
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture()
def local_ok(monkeypatch):
    monkeypatch.setattr(downloader, "check_redirect_target", lambda url: None)   # allow 127.0.0.1 only inside this test


def test_direct_download_and_redirect(settings, tmp_path, local_ok):
    srv = serve({"/a.mp4": (302, {"Location": "/b.mp4"}, b""), "/b.mp4": (200, {"Content-Type": "video/mp4"}, b"x" * 5000)})
    url = f"http://127.0.0.1:{srv.server_port}/a.mp4"
    res = downloader.download_media(ValidatedURL(url, "direct", "127.0.0.1"), tmp_path, settings)
    assert res.path.read_bytes() == b"x" * 5000
    srv.shutdown()


def test_html_rejected(settings, tmp_path, local_ok):
    srv = serve({"/a.mp4": (200, {"Content-Type": "text/html"}, b"<html>")})
    with pytest.raises(DownloadError):
        downloader.download_media(ValidatedURL(f"http://127.0.0.1:{srv.server_port}/a.mp4", "direct", "x"), tmp_path, settings)
    srv.shutdown()


def test_size_limit(settings, tmp_path, local_ok, monkeypatch):
    monkeypatch.setenv("MAX_DOWNLOAD_MB", "1")
    from accent_agent.config import get_settings
    srv = serve({"/a.mp4": (200, {"Content-Type": "video/mp4"}, b"x" * (2 * 1024 * 1024))})
    with pytest.raises(DownloadError, match="limit"):
        downloader.download_media(ValidatedURL(f"http://127.0.0.1:{srv.server_port}/a.mp4", "direct", "x"), tmp_path, get_settings())
    srv.shutdown()


def test_ssrf_redirect_blocked(settings, tmp_path, monkeypatch):
    # real guard: first hop public IP literal can't be reached offline, so simulate redirect target check directly
    from accent_agent.security import check_redirect_target
    from accent_agent.errors import InvalidURLError
    with pytest.raises(InvalidURLError):
        check_redirect_target("http://169.254.169.254/x.mp4")


def test_youtube_uses_system_certificates(settings, tmp_path, monkeypatch):
    import yt_dlp

    captured = {}

    class FakeYoutubeDL:
        def __init__(self, options):
            captured.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def extract_info(self, url, download):
            if download:
                output = tmp_path / "media.mp3"
                output.write_bytes(b"audio")
            return {"title": "test", "duration": 1}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYoutubeDL)
    result = downloader.download_media(
        ValidatedURL("https://www.youtube.com/watch?v=example", "youtube", "youtube.com"),
        tmp_path,
        settings,
    )

    assert result.path.read_bytes() == b"audio"
    assert "no-certifi" in captured["compat_opts"]
    assert not captured.get("nocheckcertificate", False)


