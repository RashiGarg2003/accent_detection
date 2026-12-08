"""Security layer: strict URL validation and SSRF protection.

Only three kinds of links are accepted:
  * YouTube video links
  * Loom share/embed links
  * Direct media links (.mp4, .webm, .mp3, ...) on a *public* host

Everything else (file://, localhost, private IP ranges, cloud-metadata
addresses, URLs with credentials, odd ports, ...) is rejected before any
network request is made by the application.
"""
from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from urllib.parse import urlparse

from common.exceptions import InvalidURLError

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"}
LOOM_HOSTS = {"loom.com", "www.loom.com"}
MEDIA_EXTENSIONS = (".mp4", ".m4v", ".mov", ".webm", ".mkv", ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac")
MAX_URL_LENGTH = 2048
_BAD_CHARS = re.compile(r"[\s\x00-\x1f\x7f]")


@dataclass(frozen=True)
class ValidatedURL:
    url: str
    kind: str  # "youtube" | "loom" | "direct"
    host: str


def is_public_address(ip_text: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_text.split("%")[0])
    except ValueError:
        return False
    return ip.is_global and not ip.is_multicast


def assert_public_host(host: str) -> None:
    """Raise InvalidURLError unless every address behind `host` is public."""
    try:
        ipaddress.ip_address(host)
        addresses = {host}
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        except socket.gaierror:
            raise InvalidURLError(f"Could not resolve host '{host}'. Check the link and your internet connection.")
        addresses = {info[4][0] for info in infos}
    if any(not is_public_address(a) for a in addresses):
        raise InvalidURLError("Blocked: this link points to a private, local or reserved network address.")


def _looks_like_youtube_video(host: str, parsed) -> bool:
    path = parsed.path or ""
    if host in ("youtu.be", "www.youtu.be"):
        return len(path.strip("/")) >= 5
    if path == "/watch":
        return "v=" in (parsed.query or "")
    return bool(re.match(r"^/(shorts|live|embed|v)/[\w-]{5,}", path))


def validate_url(raw: str) -> ValidatedURL:
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidURLError("Please enter a video URL.")
    url = raw.strip()
    if len(url) > MAX_URL_LENGTH:
        raise InvalidURLError("The URL is too long.")
    if _BAD_CHARS.search(url):
        raise InvalidURLError("The URL contains spaces or control characters.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise InvalidURLError("Only http:// and https:// links are allowed.")
    if not parsed.hostname:
        raise InvalidURLError("The URL has no host name.")
    if parsed.username or parsed.password:
        raise InvalidURLError("URLs containing a username or password are not allowed.")
    try:
        port = parsed.port
    except ValueError:
        raise InvalidURLError("The URL has an invalid port.")
    if port not in (None, 80, 443):
        raise InvalidURLError("Only the standard web ports (80/443) are allowed.")

    host = parsed.hostname.lower().rstrip(".")
    path = parsed.path or ""

    if host in YOUTUBE_HOSTS:
        if not _looks_like_youtube_video(host, parsed):
            raise InvalidURLError("This does not look like a YouTube video link (expected /watch?v=..., youtu.be/..., /shorts/...).")
        return ValidatedURL(url, "youtube", host)

    if host in LOOM_HOSTS:
        if not re.match(r"^/(share|embed)/[A-Za-z0-9]+", path):
            raise InvalidURLError("This does not look like a Loom share link (expected loom.com/share/...).")
        return ValidatedURL(url, "loom", host)

    if not path.lower().endswith(MEDIA_EXTENSIONS):
        raise InvalidURLError(
            "Unsupported link. Use a YouTube link, a Loom share link, or a direct media link ending in "
            + ", ".join(MEDIA_EXTENSIONS[:4]) + " etc."
        )
    assert_public_host(host)
    return ValidatedURL(url, "direct", host)


def check_redirect_target(url: str) -> None:
    """Validate every hop of a redirect chain for direct downloads."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise InvalidURLError("Blocked redirect to an unsupported address.")
    if parsed.username or parsed.password:
        raise InvalidURLError("Blocked redirect containing a username or password.")
    try:
        port = parsed.port
    except ValueError:
        raise InvalidURLError("Blocked redirect with an invalid port.")
    if port not in (None, 80, 443):
        raise InvalidURLError("Blocked redirect using a non-standard web port.")
    assert_public_host(parsed.hostname.lower().rstrip("."))
