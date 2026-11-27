"""Input resolution and downloading.

Inputs can be any mix of:
  * URLs supported by yt-dlp (YouTube, YouTube Music, SoundCloud, Bandcamp, Vimeo, TikTok,
    Twitch VODs, Mixcloud, Dailymotion, Bilibili, X/Twitter, Instagram, ... 1000+ sites)
  * playlist / channel / album URLs (expanded into their items)
  * text files with one URL or path per line (``#`` comments allowed)
  * local audio/video files or directories of them
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

MEDIA_EXTS = {
    ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aif", ".aiff", ".alac",
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".flv",
}


@dataclass
class Track:
    """One piece of media to be separated."""

    source: str  # URL or local path
    path: Path | None = None  # downloaded / local media file
    title: str = ""
    artist: str = ""
    album: str = ""
    track_id: str = ""
    extractor: str = "local"
    duration: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        if self.artist and self.title and self.artist.lower() not in self.title.lower():
            return f"{self.artist} - {self.title}"
        return self.title or (self.path.stem if self.path else self.source)


# Browsers tried (in order) when a site asks to "sign in to confirm you're not a bot".
# This only re-uses the session already in your own browser; nothing is logged into.
COOKIE_BROWSERS = ["firefox", "edge", "chrome", "brave", "vivaldi", "opera", "chromium", "safari"]

_LOGIN_HINTS = ("sign in to confirm", "confirm you're not a bot", "confirm you’re not a bot", "use --cookies",
                "cookies-from-browser", "login required", "only works when logged-in", "requires authentication")


def friendly_error(e: BaseException | str) -> str:
    """Turn yt-dlp's error text into something a person can act on."""
    msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e)).replace("ERROR: ", "").strip()
    low = msg.lower()
    if "drm" in low:
        return "This track is DRM-protected by the site, so it can't be downloaded."
    if "private video" in low or "this video is private" in low:
        return "This video is private."
    if "members-only" in low or "join this channel" in low:
        return "This video is for channel members only."
    if "video unavailable" in low or "has been removed" in low:
        return "This video is unavailable (removed or blocked in your country)."
    if any(h in low for h in _LOGIN_HINTS):
        return ("The site asked for a sign-in and no usable browser session was found. "
                "Open the site once in Firefox (or your usual browser) and try again.")
    if "http error 403" in low:
        return "The site refused the download (HTTP 403). Updating the app usually fixes this."
    return msg.splitlines()[0][:300] if msg else "Unknown error"


def bundled_tool(name: str) -> str | None:
    """Find ffmpeg / deno shipped next to the app (PyInstaller) or on PATH."""
    exe = name + (".exe" if os.name == "nt" else "")
    roots = []
    if getattr(sys, "frozen", False):
        roots += [Path(sys.executable).parent, Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))]
    roots.append(Path(__file__).resolve().parent)
    for r in roots:
        for cand in (r / exe, r / "bin" / exe):
            if cand.exists():
                return str(cand)
    found = shutil.which(name)
    if found:
        return found
    # pip-installed tools (e.g. the "deno" package) live next to the Python interpreter
    py_dir = Path(sys.executable).parent
    for cand in (py_dir / exe, py_dir / "Scripts" / exe):
        if cand.exists():
            return str(cand)
    return None


def search(query: str, limit: int = 20, site: str = "youtube") -> list[dict]:
    """Search YouTube (or SoundCloud) without downloading. Returns lightweight result dicts."""
    import yt_dlp

    prefix = {"youtube": "ytsearch", "soundcloud": "scsearch"}.get(site, "ytsearch")
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"{prefix}{limit}:{query}", download=False)
    results = []
    for e in (info or {}).get("entries") or []:
        if not e:
            continue
        url = e.get("url") or e.get("webpage_url") or ""
        if site == "youtube" and e.get("id") and not url.startswith("http"):
            url = f"https://www.youtube.com/watch?v={e['id']}"
        thumbs = e.get("thumbnails") or []
        thumb = None
        for t in thumbs:  # prefer a small-ish thumbnail
            if t.get("url") and (t.get("width") or 0) <= 400:
                thumb = t["url"]
        if thumb is None and thumbs:
            thumb = thumbs[-1].get("url")
        if not thumb and site == "youtube" and e.get("id"):
            thumb = f"https://i.ytimg.com/vi/{e['id']}/mqdefault.jpg"
        results.append({
            "title": e.get("title") or url,
            "channel": e.get("channel") or e.get("uploader") or "",
            "duration": e.get("duration"),
            "url": url,
            "thumbnail": thumb,
            "live": e.get("live_status") == "is_live",
        })
    return results


def is_url(s: str) -> bool:
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s)) or s.startswith("ytsearch")


def safe_filename(name: str, max_len: int = 150) -> str:
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .")
    name = re.sub(r"\s+", " ", name)
    return (name[:max_len].rstrip(" .") or "untitled")


def expand_inputs(items: list[str]) -> list[str]:
    """Flatten text files / directories into a list of URLs and media paths."""
    out: list[str] = []
    for item in items:
        p = Path(item).expanduser()
        if not is_url(item) and p.is_dir():
            out.extend(str(f) for f in sorted(p.rglob("*")) if f.suffix.lower() in MEDIA_EXTS)
        elif not is_url(item) and p.is_file() and p.suffix.lower() in {".txt", ".list", ".csv"}:
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.split(",")[0].strip() if p.suffix.lower() == ".csv" else line.strip()
                if line and not line.startswith("#"):
                    out.extend(expand_inputs([line]))
        else:
            out.append(item)
    return out


class Downloader:
    def __init__(
        self,
        download_dir: Path,
        cookies: str | None = None,
        cookies_from_browser: str | None = None,
        archive: Path | None = None,
        playlist_items: str | None = None,
        max_items: int | None = None,
        rate_limit: str | None = None,
        proxy: str | None = None,
        extra_opts: dict | None = None,
        verbose: bool = False,
        auto_cookies: bool = True,
        progress: Callable[[Track, float], None] | None = None,
    ):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.cookies = cookies
        self.cookies_from_browser = cookies_from_browser
        self.archive = archive
        self.playlist_items = playlist_items
        self.max_items = max_items
        self.rate_limit = rate_limit
        self.proxy = proxy
        self.extra_opts = extra_opts or {}
        self.verbose = verbose
        self.auto_cookies = auto_cookies
        self.progress = progress

    # ------------------------------------------------------------------ yt-dlp options
    def _base_opts(self) -> dict:
        opts: dict = {
            "quiet": not self.verbose,
            "no_warnings": not self.verbose,
            "noprogress": not self.verbose,
            "ignoreerrors": False,
            "retries": 10,
            "fragment_retries": 10,
            "concurrent_fragment_downloads": 4,
            "noplaylist": False,
        }
        deno = bundled_tool("deno")
        if deno:  # YouTube's player challenges need a JavaScript runtime
            opts["js_runtimes"] = {"deno": {"path": deno}}
        ffmpeg = bundled_tool("ffmpeg")
        if ffmpeg:
            opts["ffmpeg_location"] = ffmpeg
        if self.cookies:
            opts["cookiefile"] = self.cookies
        if self.cookies_from_browser:
            # "chrome", "firefox", "firefox:profile", "chrome+gnomekeyring:Profile 1"...
            browser, _, profile = self.cookies_from_browser.partition(":")
            keyring = None
            if "+" in browser:
                browser, keyring = browser.split("+", 1)
            opts["cookiesfrombrowser"] = (browser, profile or None, keyring, None)
        if self.rate_limit:
            from yt_dlp.utils import parse_bytes

            opts["ratelimit"] = parse_bytes(self.rate_limit)
        if self.proxy:
            opts["proxy"] = self.proxy
        opts.update(self.extra_opts)
        return opts

    # ------------------------------------------------------------------ enumeration
    def enumerate(self, inputs: list[str]) -> list[Track]:
        """Resolve inputs into individual tracks (playlists expanded, nothing downloaded yet).

        Inputs that could not be read are recorded in ``self.errors`` as (input, message).
        """
        self.errors: list[tuple[str, str]] = []
        tracks: list[Track] = []
        for item in expand_inputs(inputs):
            if not is_url(item):
                p = Path(item).expanduser().resolve()
                if not p.exists():
                    log.error("Input not found: %s", item)
                    self.errors.append((item, "File not found"))
                    continue
                tracks.append(Track(source=str(p), path=p, title=p.stem, track_id=_hash(str(p))))
                continue
            tracks.extend(self._enumerate_url(item))
        if self.max_items:
            tracks = tracks[: self.max_items]
        return tracks

    def _enumerate_url(self, url: str) -> list[Track]:
        import yt_dlp

        opts = self._base_opts() | {"extract_flat": "in_playlist", "skip_download": True}
        if self.playlist_items:
            opts["playlist_items"] = self.playlist_items
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as e:  # noqa: BLE001 - yt-dlp raises many types
            log.error("Could not read %s: %s", url, friendly_error(e))
            self.errors.append((url, friendly_error(e)))
            return []
        if info is None:
            return []
        entries = info.get("entries")
        if entries is None:
            return [self._track_from_info(url, info)]
        tracks = []
        for e in entries:
            if not e:
                continue
            entry_url = e.get("webpage_url") or e.get("url") or e.get("original_url")
            if not entry_url:
                continue
            if not is_url(entry_url) and e.get("ie_key") == "Youtube":
                entry_url = f"https://www.youtube.com/watch?v={entry_url}"
            t = self._track_from_info(entry_url, e)
            t.album = t.album or info.get("title") or ""
            tracks.append(t)
        log.info("Playlist %s: %d items", info.get("title") or url, len(tracks))
        return tracks

    @staticmethod
    def _track_from_info(url: str, info: dict) -> Track:
        return Track(
            source=url,
            title=info.get("track") or info.get("title") or "",
            artist=info.get("artist") or info.get("creator") or info.get("uploader") or info.get("channel") or "",
            album=info.get("album") or "",
            track_id=str(info.get("id") or _hash(url)),
            extractor=(info.get("extractor_key") or info.get("ie_key") or "web").lower(),
            duration=info.get("duration"),
        )

    # ------------------------------------------------------------------ download
    def download(self, track: Track) -> Track:
        """Download the best available audio for ``track`` (no-op for local files).

        If the site demands a sign-in (YouTube's bot check, some Vimeo pages), retry
        automatically using the cookies already stored in your own browsers.
        """
        if track.path is not None and track.path.exists():
            return track
        try:
            return self._download(track, None)
        except Exception as first:  # noqa: BLE001
            text = str(first).lower()
            if not (self.auto_cookies and not self.cookies and not self.cookies_from_browser
                    and any(h in text for h in _LOGIN_HINTS)):
                raise
            for browser in COOKIE_BROWSERS:
                try:
                    log.info("Site asked for sign-in; retrying with %s cookies", browser)
                    return self._download(track, browser)
                except Exception as e:  # noqa: BLE001 - browser missing / locked / still refused
                    log.debug("%s cookies did not work: %s", browser, e)
            raise first

    def _download(self, track: Track, browser: str | None) -> Track:
        import yt_dlp

        outtmpl = str(self.download_dir / "%(extractor_key)s" / "%(id)s.%(ext)s")
        opts = self._base_opts() | {
            "format": "bestaudio/best",
            "outtmpl": outtmpl,
            "noplaylist": True,
            "overwrites": False,
            "writethumbnail": False,
        }
        if browser:
            opts["cookiesfrombrowser"] = (browser, None, None, None)
        if self.archive:
            opts["download_archive"] = str(self.archive)
        if self.progress:
            def hook(d, _t=track):
                if d.get("status") == "downloading":
                    total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                    if total:
                        self.progress(_t, min(1.0, d.get("downloaded_bytes", 0) / total))
                elif d.get("status") == "finished":
                    self.progress(_t, 1.0)
            opts["progress_hooks"] = [hook]
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(track.source, download=True)
            if info is None:
                raise RuntimeError(f"yt-dlp returned nothing for {track.source} (already in archive?)")
            if info.get("entries"):
                info = next(e for e in info["entries"] if e)
            filepath = None
            for d in info.get("requested_downloads") or []:
                filepath = d.get("filepath") or d.get("_filename")
            if not filepath:
                filepath = ydl.prepare_filename(info)
        path = Path(filepath)
        if not path.exists():
            raise RuntimeError(f"Download finished but file not found: {path}")
        updated = self._track_from_info(track.source, info)
        updated.album = updated.album or track.album
        updated.path = path
        return updated


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:10]
