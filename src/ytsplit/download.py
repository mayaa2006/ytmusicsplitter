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
import re
from dataclasses import dataclass, field
from pathlib import Path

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
        """Resolve inputs into individual tracks (playlists expanded, nothing downloaded yet)."""
        tracks: list[Track] = []
        for item in expand_inputs(inputs):
            if not is_url(item):
                p = Path(item).expanduser().resolve()
                if not p.exists():
                    log.error("Input not found: %s", item)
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
            log.error("Could not read %s: %s", url, e)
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
        """Download the best available audio for ``track`` (no-op for local files)."""
        if track.path is not None and track.path.exists():
            return track
        import yt_dlp

        outtmpl = str(self.download_dir / "%(extractor_key)s" / "%(id)s.%(ext)s")
        opts = self._base_opts() | {
            "format": "bestaudio/best",
            "outtmpl": outtmpl,
            "noplaylist": True,
            "overwrites": False,
            "writethumbnail": False,
        }
        if self.archive:
            opts["download_archive"] = str(self.archive)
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
