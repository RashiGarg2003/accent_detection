"""Tool: download media (yt-dlp for YouTube/Loom, guarded HTTP for direct links)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse, urljoin

import requests

from common.exceptions import DownloadError, InvalidURLError
from configuration.settings import Settings
from services.security_service import ValidatedURL, check_redirect_target

MAX_REDIRECTS = 5
UA = "Mozilla/5.0 (compatible; AccentDetectionAgent/1.0)"


def _is_tls_error(message: str) -> bool:
    text = message.lower()
    return any(marker in text for marker in ("ssl:", "certificate", "tls"))


@dataclass
class DownloadResult:
    path: Path
    title: str
    duration: float | None
    source: str


def download_media(validated: ValidatedURL, workdir: Path, settings: Settings) -> DownloadResult:
    """Download validated media into the working directory using configured limits."""
    workdir.mkdir(parents=True, exist_ok=True)
    if validated.kind == "direct":
        return _download_direct(validated.url, workdir, settings)
    return _download_ytdlp(validated.url, workdir, settings, validated.kind)


def _download_direct(url: str, workdir: Path, settings: Settings) -> DownloadResult:
    max_bytes = settings.max_download_mb * 1024 * 1024
    current = url
    try:
        with requests.Session() as session:
            response = None
            for _ in range(MAX_REDIRECTS + 1):
                check_redirect_target(current)
                response = session.get(current, stream=True, allow_redirects=False, timeout=(10, 30), headers={"User-Agent": UA})
                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("Location")
                    response.close()
                    if not location:
                        raise DownloadError("The server sent a redirect without a target.")
                    current = urljoin(current, location)
                    response = None
                    continue
                break
            if response is None:
                raise DownloadError("Too many redirects.")
            with response:
                if response.status_code != 200:
                    raise DownloadError(f"The server returned HTTP {response.status_code}.")
                ctype = response.headers.get("Content-Type", "").lower()
                if ctype.startswith("text/") or "html" in ctype:
                    raise DownloadError("The link returned a web page, not a media file.")
                length = response.headers.get("Content-Length", "")
                if length.isdigit() and int(length) > max_bytes:
                    raise DownloadError(f"File is larger than the {settings.max_download_mb} MB limit.")
                suffix = Path(urlparse(current).path).suffix.lower() or ".bin"
                dest = workdir / f"media{suffix}"
                total = 0
                with open(dest, "wb") as fh:
                    for chunk in response.iter_content(1 << 16):
                        total += len(chunk)
                        if total > max_bytes:
                            raise DownloadError(f"File exceeded the {settings.max_download_mb} MB limit while downloading.")
                        fh.write(chunk)
    except InvalidURLError as exc:
        raise DownloadError(exc.message)
    except requests.RequestException as exc:
        raise DownloadError(f"Network error while downloading: {exc}")
    return DownloadResult(dest, Path(urlparse(url).path).name or "media", None, "direct")


def _download_ytdlp(url: str, workdir: Path, settings: Settings, kind: str) -> DownloadResult:
    import yt_dlp
    from yt_dlp.utils import DownloadError as YtDlpError

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "media.%(ext)s"),
        "max_filesize": settings.max_download_mb * 1024 * 1024,
        "socket_timeout": 30,
        "retries": 3,
        "restrictfilenames": True,
        "compat_opts": ["no-certifi"],
    }
    from mcp_integration import mcp_client

    ffmpeg = mcp_client.invoke_tool("ffmpeg_exe", {})
    if ffmpeg:
        opts["ffmpeg_location"] = ffmpeg
    if settings.ytdlp_cookies_file and Path(settings.ytdlp_cookies_file).is_file():
        opts["cookiefile"] = settings.ytdlp_cookies_file

    def download_with(opts_to_use: dict) -> tuple[dict, float | None]:
        with yt_dlp.YoutubeDL(opts_to_use) as ydl:
            info = ydl.extract_info(url, download=False)
            if info is None:
                raise DownloadError("Could not read video information.")
            if info.get("is_live"):
                raise DownloadError("Live streams are not supported.")
            duration = info.get("duration")
            if duration and duration > settings.max_video_minutes * 60:
                raise DownloadError(
                    f"The video is {duration / 60:.0f} minutes long; "
                    f"the limit is {settings.max_video_minutes} minutes (MAX_VIDEO_MINUTES)."
                )
            ydl.extract_info(url, download=True)
            return info, float(duration) if duration else None

    try:
        info, duration = download_with(opts)
    except YtDlpError as exc:
        message = str(exc).replace("ERROR: ", "").strip()
        hint = " Try updating yt-dlp: pip install -U yt-dlp" if kind == "youtube" else ""
        if _is_tls_error(message):
            hint += " Check your HTTPS proxy and trusted certificate settings."
        raise DownloadError(f"Download failed: {message[:300]}{hint}")
    files = [p for p in workdir.glob("media.*") if p.suffix not in (".part", ".ytdl") and p.is_file()]
    if not files:
        raise DownloadError("The download finished but no media file was produced (it may exceed the size limit).")
    path = max(files, key=lambda p: p.stat().st_size)
    return DownloadResult(path, info.get("title") or "video", float(duration) if duration else None, kind)
