"""Rebuild the source files of a DAW project (or a list of file names) from YouTube.

You give it either

  * a Mixcraft project (``.mx9``): every audio file the project uses is read, together with
    the exact length of that file, which pins down *which* upload of a song it came from, or
  * a text file with one wanted file name per line, e.g. ``1_Lorde - Supercut (Audio)_(Vocals).wav``
    (optionally followed by ``| <YouTube link>`` and/or ``| 4:37.641``), or
  * a ``.json`` list written by this module (edit it to pin links by hand).

File names follow the UVR convention ``[section_]<source title>_(<Stem>).<ext>``. The source
title is searched on YouTube; when the length is known, the result whose length matches is
picked, so the intro (and every clip position in your project) lines up. The song is then
split and each stem is saved under exactly the file name you asked for.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import shutil
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Callable

log = logging.getLogger(__name__)

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aif", ".aiff")
LENGTH_TOLERANCE = 1.5  # seconds; YouTube search reports whole seconds
LENGTH_WARN = 0.25  # after download: warn if the real length is off by more than this

_STEM_RE = re.compile(r"^(?P<base>.+)_\((?P<stem>[^()]+)\)$")
_SECTION_RE = re.compile(r"^(?P<section>\d+)_(?P<rest>.+)$")
# Tags that YouTube-to-MP3 sites add to file names; not part of the YouTube title.
_CONVERTER_PREFIX = re.compile(
    r"^(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:net|xyz|fr|ca|info|za|com|org|io|cc|to|me|ws|biz|co|de|nl|ru|in|uk)"
    r"\s+-\s+", re.I)
_CONVERTER_TAGS = re.compile(
    r"\s*[\[(](?:\d{2,3}\s*kbps|hq|hd|youtube|mp3|audio extracted|ytmp3[^)\]]*)[\])]", re.I)
# Characters the converters dropped, put back for searching.
_RESTORE = [
    (re.compile(r"\bF ck\b"), "F*ck"), (re.compile(r"\bf ck\b"), "f*ck"), (re.compile(r"\bSh t\b"), "Sh*t"),
    (re.compile(r"\b(\w+) (s|t|re|ll|ve|m|d)\b(?= )"), r"\1'\2"),
    (re.compile(r"\bFlorence The Machine\b", re.I), "Florence + The Machine"),
]
_BAD_WORDS = ("cover", "live", "remix", "sped up", "slowed", "nightcore", "8d", "reverb", "karaoke",
              "instrumental", "acapella", "a cappella", "reaction", "1 hour", "loop", "mashup", "lofi", "lo fi",
              "bass boosted", "tiktok", "piano version", "acoustic")


# ============================================================================== stems
def _norm_stem(label: str) -> str:
    return re.sub(r"[\s_-]+", " ", label.strip().lower())


# stem label in the file name -> (pipeline output key, Options fields it needs)
_STEMS: dict[str, tuple[str, dict]] = {
    "vocals": ("vocals", {}), "vocal": ("vocals", {}), "voice": ("vocals", {}),
    "instrumental": ("instrumental", {}), "inst": ("instrumental", {}), "music": ("instrumental", {}),
    "no vocals": ("instrumental", {}), "karaoke": ("instrumental", {}),
    "original": ("original", {"keep_source": True}), "source": ("original", {"keep_source": True}),
    **{k: (f"instruments/{k}", {"instruments": True}) for k in ("drums", "bass", "guitar", "piano", "other")},
    **{k: (f"drums/{v}", {"instruments": True, "drum_kit": True})
       for k, v in {"kick": "kick", "snare": "snare", "toms": "toms", "tom": "toms", "hihat": "hihat",
                    "hi hat": "hihat", "hh": "hihat", "ride": "ride", "crash": "crash", "cymbals": "crash"}.items()},
    "woodwinds": ("instruments/woodwinds", {"woodwinds": True}),
    "lead vocals": ("voices/lead_vocals", {"lead_backing": True}),
    "lead": ("voices/lead_vocals", {"lead_backing": True}),
    "backing vocals": ("voices/backing_vocals", {"lead_backing": True}),
    "backing": ("voices/backing_vocals", {"lead_backing": True}),
    "male": ("voices/male_vocals", {"gender": True}), "male vocals": ("voices/male_vocals", {"gender": True}),
    "female": ("voices/female_vocals", {"gender": True}),
    "female vocals": ("voices/female_vocals", {"gender": True}),
    "no reverb": ("voices/vocals_dry", {"dereverb": True}), "dry vocals": ("voices/vocals_dry", {"dereverb": True}),
}


def stem_target(label: str) -> tuple[str, dict] | None:
    """Map a stem label from a file name ("Vocals", "Drums", "Synth", ...) to what the pipeline makes."""
    from .models import MEGA53_STEMS

    key = _norm_stem(label)
    if key in _STEMS:
        return _STEMS[key]
    for stem, friendly in MEGA53_STEMS.items():
        names = {_norm_stem(stem), _norm_stem(friendly), _norm_stem(friendly.split(" (")[0])}
        if key in names:
            return f"extra/{stem.replace('-', '_')}", {"instruments_by_name": [stem]}
    return None


# ============================================================================== data
@dataclass
class Output:
    filename: str  # exact file name to write
    stem: str  # label as written in the name, e.g. "Vocals"
    section: str = ""

    @property
    def target(self) -> tuple[str, dict] | None:
        return stem_target(self.stem)


@dataclass
class Source:
    """One song to fetch; may produce several output files (vocals, instrumental, ...)."""

    name: str  # source title as it appears in the file names (section prefix removed)
    query: str = ""  # what is searched on YouTube
    length: float | None = None  # seconds, exact length of the file the project used
    outputs: list[Output] = field(default_factory=list)
    clips: int = 0  # how many clips use it (Mixcraft only)
    url: str | None = None  # chosen / pinned video
    pinned: bool = False  # set by hand: never replaced by matching
    match_title: str = ""
    match_channel: str = ""
    match_duration: float | None = None
    status: str = "new"  # new | matched | review | done | failed | skipped
    note: str = ""
    candidates: list[dict] = field(default_factory=list)

    @property
    def delta(self) -> float | None:
        if self.length is None or self.match_duration is None:
            return None
        return self.match_duration - self.length

    def needs(self) -> tuple[list[str], dict]:
        """(pipeline keys to produce, merged Options fields)."""
        keys, opts = [], {}
        for o in self.outputs:
            t = o.target
            if t is None:
                continue
            keys.append(t[0])
            for k, v in t[1].items():
                if isinstance(v, list):
                    opts[k] = sorted(set(opts.get(k, [])) | set(v))
                else:
                    opts[k] = v
        return keys, opts


@dataclass
class ProjectList:
    sources: list[Source]
    output_dir: str | None = None  # where the project expects the files
    origin: str = ""  # file it was read from
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (file, why) not rebuildable

    # ---------------------------------------------------------------- json
    def to_json(self) -> str:
        data = {
            "ytsplit_list": 1,
            "origin": self.origin,
            "output_dir": self.output_dir,
            "sources": [
                {k: v for k, v in asdict(s).items() if k != "candidates" or v}
                for s in self.sources
            ],
            "skipped": [{"file": f, "why": w} for f, w in self.skipped],
        }
        return json.dumps(data, indent=2, ensure_ascii=False)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, text: str, origin: str = "") -> ProjectList:
        data = json.loads(text)
        sources = []
        for s in data.get("sources", []):
            outs = [Output(**o) for o in s.pop("outputs", [])]
            known = {f for f in Source.__dataclass_fields__}
            sources.append(Source(outputs=outs, **{k: v for k, v in s.items() if k in known}))
        for s in sources:
            s.query = s.query or clean_title(s.name)
            if s.url and s.status == "new":
                s.status, s.pinned = "matched", True
        return cls(sources, data.get("output_dir"), origin or data.get("origin", ""),
                   [(x["file"], x["why"]) for x in data.get("skipped", [])])

    # ---------------------------------------------------------------- summary
    @property
    def files(self) -> list[str]:
        return [o.filename for s in self.sources for o in s.outputs]


# ============================================================================== names
def parse_filename(filename: str) -> tuple[str, str, str] | None:
    """``1_Lorde - Supercut (Audio)_(Vocals).wav`` -> ("1", "Lorde - Supercut (Audio)", "Vocals").

    Returns None if the name has neither a section prefix nor a stem suffix (not a split file).
    """
    stem_part = Path(filename).name
    for ext in AUDIO_EXTS:
        if stem_part.lower().endswith(ext):
            stem_part = stem_part[: -len(ext)]
            break
    section = ""
    m = _SECTION_RE.match(stem_part)
    if m:
        section, stem_part = m["section"], m["rest"]
    m = _STEM_RE.match(stem_part)
    if m:
        return section, m["base"].strip(), m["stem"].strip()
    if section:
        return section, stem_part.strip(), "Original"
    return None


def clean_title(name: str) -> str:
    """Turn a converter-mangled file title back into something YouTube search understands."""
    t = _CONVERTER_PREFIX.sub("", name.strip())
    t = _CONVERTER_TAGS.sub("", t)
    for rx, rep in _RESTORE:
        t = rx.sub(rep, t)
    return re.sub(r"\s+", " ", t).strip(" -")


def _norm_text(s: str) -> str:
    s = s.lower().replace("&", " and ").replace("+", " and ")
    s = re.sub(r"[’'`]", "", s)
    s = re.sub(r"[^\w]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def title_similarity(want: str, title: str, channel: str = "") -> float:
    """0..1: how well a YouTube result's title (and channel) matches the wanted title."""
    a, b = _norm_text(want), _norm_text(title)
    if not a or not b:
        return 0.0
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    hay = set(_norm_text(f"{title} {channel}").split())
    words = [w for w in a.split() if w not in {"and", "the", "a", "of"}] or a.split()
    coverage = sum(w in hay for w in words) / len(words)
    return 0.4 * ratio + 0.6 * coverage


def _bad_word_penalty(want: str, title: str) -> float:
    w, t = f" {_norm_text(want)} ", f" {_norm_text(title)} "
    return sum(0.25 for bw in _BAD_WORDS if f" {bw} " in t and f" {bw} " not in w)


def fmt_len(sec: float | None) -> str:
    if sec is None:
        return "?"
    m, s = divmod(sec, 60)
    return f"{int(m)}:{s:06.3f}" if sec != int(sec) else f"{int(m)}:{int(s):02d}"


def parse_length(text: str) -> float | None:
    text = text.strip()
    m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", text)
    if m:
        h, mi, s = m.groups()
        return int(h or 0) * 3600 + int(mi) * 60 + float(s)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*s?", text)
    return float(m[1]) if m else None


# ============================================================================== readers
def _group(entries: list[tuple[str, float | None, int, str | None]]) -> tuple[list[Source], list[tuple[str, str]]]:
    """entries: (file name, length, clip count, pinned url) -> Sources grouped by song + length."""
    groups: dict[str, list[Source]] = {}
    skipped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for fname, length, clips, url in entries:
        if fname in seen:
            continue
        seen.add(fname)
        parsed = parse_filename(fname)
        if parsed is None:
            skipped.append((fname, "not a split file (no section number or _(Stem) in the name)"))
            continue
        section, base, stem = parsed
        if stem_target(stem) is None:
            skipped.append((fname, f"unknown stem '{stem}'"))
            continue
        # same title = same song, unless both lengths are known and differ (two different uploads)
        same = groups.setdefault(base, [])
        src = next((s for s in same if s.length is None or length is None or abs(s.length - length) < 0.5), None)
        if src is None:
            src = Source(name=base, query=clean_title(base), length=length)
            same.append(src)
        src.length = src.length or length
        src.outputs.append(Output(fname, stem, section))
        src.clips += clips
        if url and not src.url:
            src.url, src.pinned, src.status = url, True, "matched"
    return [s for same in groups.values() for s in same], skipped


def read_mixcraft(path: Path) -> tuple[list[tuple[str, float | None, int]], str | None]:
    """Audio files used by a Mixcraft project: [(file name, length in s, clip count)], common folder."""
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:11] != b"MXC":
        raise ValueError(f"{path} is not a Mixcraft project (.mx*)")
    found: dict[str, list] = {}
    order: list[str] = []
    folders: dict[str, int] = {}
    off = 12
    while off + 8 <= len(data):
        cid = data[off:off + 4]
        size = struct.unpack("<I", data[off + 4:off + 8])[0]
        body = data[off + 8:off + 8 + size]
        if cid == b"ClpA" and size >= 576:
            raw = body[8:528].split(b"\0")[0]
            full = raw.decode("cp1252", errors="replace")
            length_ms = struct.unpack("<d", body[568:576])[0]
            length = length_ms / 1000 if 0 < length_ms < 36_000_000 else None
            if full and full.lower().endswith(AUDIO_EXTS):
                name = PureWindowsPath(full).name
                if name not in found:
                    found[name] = [length, 0]
                    order.append(name)
                    folder = str(PureWindowsPath(full).parent)
                    folders[folder] = folders.get(folder, 0) + 1
                found[name][1] += 1
        off += 8 + size + (size & 1)
    if not found:  # unknown layout: fall back to scanning for paths (no lengths)
        for m in re.finditer(rb"[A-Za-z]:\\[^\0\x01-\x1f]{3,400}?\.(?:wav|flac|mp3|ogg|m4a|aiff?)", data, re.I):
            name = PureWindowsPath(m.group().decode("cp1252", "replace")).name
            if name not in found:
                found[name] = [None, 1]
                order.append(name)
    folder = max(folders, key=folders.get) if folders else None
    return [(n, found[n][0], found[n][1]) for n in order], folder


def load(path: Path) -> ProjectList:
    """Read a Mixcraft project, a .txt list of file names, or a saved .json list."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return ProjectList.from_json(path.read_text(encoding="utf-8-sig"), origin=str(path))
    if suffix.startswith(".mx"):
        entries, folder = read_mixcraft(path)
        sources, skipped = _group([(n, ln, c, None) for n, ln, c in entries])
        return ProjectList(sources, folder, str(path), skipped)
    # plain text: "file name [| url] [| length]"
    entries = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip().strip('"')
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in re.split(r"\s*(?:\||\t)\s*", line)]
        name, url, length = PureWindowsPath(parts[0]).name, None, None
        for p in parts[1:]:
            if re.match(r"^https?://", p):
                url = p
            elif parse_length(p) is not None:
                length = parse_length(p)
        entries.append((name, length, 0, url))
    sources, skipped = _group(entries)
    return ProjectList(sources, None, str(path), skipped)


# ============================================================================== matching
SearchFn = Callable[[str, int], list[dict]]


def _default_search(query: str, limit: int) -> list[dict]:
    from .download import search

    return search(query, limit=limit, site="youtube")


def rank(src: Source, results: list[dict]) -> list[dict]:
    """Score search results for a source; best first. Adds 'score', 'similarity', 'delta'."""
    out = []
    for r in results:
        if r.get("live") or not r.get("url"):
            continue
        dur = r.get("duration")
        sim = title_similarity(src.query or src.name, r.get("title", ""), r.get("channel", ""))
        penalty = _bad_word_penalty(src.query or src.name, r.get("title", ""))
        sim -= penalty
        delta = (dur - src.length) if (dur is not None and src.length is not None) else None
        if src.length is None:
            length_score = 0.0
        elif delta is None:
            length_score = -0.5
        elif abs(delta) <= LENGTH_TOLERANCE:
            length_score = 1.0 - abs(delta) / 10
        else:
            length_score = max(-0.5, 0.4 - abs(delta) / 30)
        out.append({**r, "similarity": round(sim, 3), "variant": penalty > 0, "delta": None if delta is None else round(delta, 3),
                    "score": round(sim + length_score, 3)})
    out.sort(key=lambda r: (not r["variant"], r["score"]), reverse=True)
    return out


def _queries(src: Source) -> list[str]:
    q = src.query or clean_title(src.name)
    bare = re.sub(r"\s*[\[(][^)\]]*[\])]", "", q).strip()
    qs = [q]
    if bare and bare != q:
        qs.append(bare)
    qs.append(f"{bare or q} audio")
    return qs


def match(src: Source, search: SearchFn | None = None, limit: int = 15, pause: float = 0.5) -> Source:
    """Find the YouTube video for ``src``. Sets url/status/candidates. Pinned sources are left alone."""
    if src.pinned and src.url:
        src.status = "matched" if src.status == "new" else src.status
        return src
    search = search or _default_search
    pool: dict[str, dict] = {}
    best = None
    for i, q in enumerate(_queries(src)):
        if i:
            time.sleep(pause)
        try:
            results = search(q, limit)
        except Exception as e:  # noqa: BLE001
            from .download import friendly_error

            src.status, src.note = "review", f"Search failed: {friendly_error(e)}"
            if not pool:
                return src
            break
        for r in results:
            pool.setdefault(r.get("url"), r)
        ranked = rank(src, list(pool.values()))
        best = ranked[0] if ranked else None
        if best and _accept(src, best):
            break
    ranked = rank(src, list(pool.values()))
    src.candidates = [
        {k: r.get(k) for k in ("title", "channel", "duration", "url", "thumbnail", "similarity", "delta", "score")}
        for r in ranked[:8]
    ]
    best = ranked[0] if ranked else None
    if best is None:
        src.status, src.note = "review", "No search results"
        return src
    _choose(src, best, auto=_accept(src, best))
    return src


def _accept(src: Source, r: dict) -> bool:
    if r.get("variant"):  # cover / live / sped up / ... that the wanted name doesn't mention
        return False
    if src.length is None:
        return r["similarity"] >= 0.6
    return r["delta"] is not None and abs(r["delta"]) <= LENGTH_TOLERANCE and r["similarity"] >= 0.35


def _choose(src: Source, r: dict, auto: bool) -> None:
    src.url = r["url"]
    src.match_title = r.get("title", "")
    src.match_channel = r.get("channel", "")
    src.match_duration = r.get("duration")
    if auto:
        src.status = "matched"
        src.note = "length matches" if src.length is not None else "title match (no length known)"
    else:
        src.status = "review"
        if src.length is not None and r.get("delta") is not None:
            src.note = f"no upload with the same length found; closest is {r['delta']:+.0f}s off"
        else:
            src.note = "no confident match"


def choose_candidate(src: Source, index: int) -> None:
    """Accept one of ``src.candidates`` by hand."""
    r = src.candidates[index]
    _choose(src, r, auto=True)
    src.pinned = True
    if src.length is not None and r.get("delta") is not None and abs(r["delta"]) > LENGTH_TOLERANCE:
        src.note = f"chosen by hand ({r['delta']:+.0f}s different length: clips may be shifted)"
    else:
        src.note = "chosen by hand"


def pin_url(src: Source, url: str, title: str = "", duration: float | None = None) -> None:
    src.url, src.pinned, src.status = url.strip(), True, "matched"
    src.match_title, src.match_duration, src.match_channel = title, duration, ""
    src.note = "link pasted by hand"


# ============================================================================== running
def outputs_exist(src: Source, out_dir: Path) -> bool:
    return all((Path(out_dir) / o.filename).exists() for o in src.outputs)


def file_length(path: Path) -> float | None:
    try:
        import soundfile as sf

        return sf.info(str(path)).duration
    except Exception:  # noqa: BLE001
        return None


class Runner:
    """Download, split and rename, one source at a time. Shares one Pipeline (models stay loaded)."""

    def __init__(self, out_dir: Path, model_dir: Path, download_dir: Path, quality: str = "balanced",
                 downloader=None, pipeline=None, verbose: bool = False, cancel_event=None,
                 progress: Callable[[Source, str, float], None] | None = None):
        self.out_dir = Path(out_dir)
        self.model_dir = Path(model_dir)
        self.download_dir = Path(download_dir)
        self.quality = quality
        self.verbose = verbose
        self.cancel_event = cancel_event
        self.progress = progress or (lambda s, text, frac: None)
        self._dl = downloader
        self._pipe = pipeline
        self._current: Source | None = None

    def _downloader(self):
        if self._dl is None:
            from .download import Downloader

            self._dl = Downloader(download_dir=self.download_dir, verbose=self.verbose,
                                  progress=lambda _t, f: self.progress(self._current, f"Downloading {f:.0%}", 0.15 * f))
        return self._dl

    def options_for(self, src: Source):
        from .pipeline import Options

        _keys, extra = src.needs()
        return Options(quality=self.quality, output_format="wav", sample_rate=44100, drop_silent=False,
                       extra_source="other", **extra)

    def _pipeline(self, options):
        from .pipeline import Pipeline

        if self._pipe is None:
            self._pipe = Pipeline(options, model_dir=self.model_dir, verbose=self.verbose)
        self._pipe.opt = options
        self._pipe.cancel_event = self.cancel_event

        def sep(label, step, total):
            self.progress(self._current, f"{label} ({step}/{total})", 0.15 + 0.85 * (step - 1) / max(1, total))

        self._pipe.progress = sep
        return self._pipe

    def run(self, src: Source, force: bool = False) -> Source:
        from . import audio
        from .download import Track, friendly_error, is_url
        from .pipeline import Cancelled

        self._current = src
        if not force and outputs_exist(src, self.out_dir):
            src.status, src.note = "done", "already there"
            self.progress(src, "Already there", 1.0)
            return src
        if not src.url:
            src.status, src.note = "skipped", "no video chosen"
            return src
        try:
            self.progress(src, "Downloading…", 0.0)
            if is_url(src.url):
                track = self._downloader().download(Track(source=src.url, title=src.name))
            else:
                p = Path(src.url)
                track = Track(source=str(p), path=p, title=p.stem)
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise Cancelled()
            opts = self.options_for(src)
            pipe = self._pipeline(opts)
            work_root = self.out_dir / ".ytsplit-work"
            res = pipe.process(track, work_root, force=True)
            self.progress(src, "Saving files", 0.98)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            got = None
            for o in src.outputs:
                key = o.target[0]
                made = res.files.get(key)
                if made is None:
                    raise RuntimeError(f"the split did not produce '{o.stem}'")
                dst = self.out_dir / o.filename
                ext = dst.suffix.lower().lstrip(".")
                if ext == "wav":
                    shutil.copyfile(made, dst)
                else:
                    tmp = audio.encode(made, dst.with_suffix(""), ext if ext in audio.FORMATS else "wav")
                    tmp.replace(dst)
                got = got or file_length(dst)
            shutil.rmtree(res.out_dir, ignore_errors=True)
            try:
                work_root.rmdir()
            except OSError:
                pass
            src.match_duration = got or src.match_duration
            d = src.delta
            src.status = "done"
            if d is not None and abs(d) > LENGTH_WARN:
                src.note = f"saved, but {d:+.2f}s different from the project's file: check the timing"
            elif d is not None:
                src.note = f"saved, length matches ({d:+.3f}s)"
            else:
                src.note = "saved"
            self.progress(src, "Done — " + src.note, 1.0)
        except Cancelled:
            src.status, src.note = "new", "stopped"
            raise
        except Exception as e:  # noqa: BLE001
            src.status, src.note = "failed", friendly_error(e)
            log.debug("details", exc_info=True)
            self.progress(src, "Failed: " + src.note, 0.0)
        return src


def write_report(plist: ProjectList, out_dir: Path) -> Path | None:
    """missing.txt with everything that is not on disk yet, and why."""
    out_dir = Path(out_dir)
    lines = []
    for s in plist.sources:
        if s.status != "done":
            for o in s.outputs:
                lines.append(f"{o.filename}\t{s.status}: {s.note or '-'}\t{s.url or ''}")
    path = out_dir / "missing.txt"
    if lines:
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    if path.exists():
        path.unlink()
    return None


MATCHES_FILE = "ytsplit-matches.json"


def default_output_dir(plist: ProjectList) -> Path:
    """The folder the project expects its files in, if it exists here; else next to the input file."""
    if plist.output_dir:
        p = Path(plist.output_dir)
        if p.is_dir():
            return p
    return Path(plist.origin).expanduser().resolve().parent if plist.origin else Path.cwd()


def reuse_matches(plist: ProjectList, out_dir: Path) -> int:
    """Copy links chosen in an earlier run (saved in ``out_dir``) onto the same songs. Returns count."""
    f = Path(out_dir) / MATCHES_FILE
    if not f.exists():
        return 0
    try:
        old = ProjectList.from_json(f.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError, KeyError):
        return 0
    prev = {(s.name, round(s.length or 0, 1)): s for s in old.sources if s.url}
    n = 0
    for s in plist.sources:
        o = prev.get((s.name, round(s.length or 0, 1)))
        if o and not s.url:
            for k in ("url", "pinned", "match_title", "match_channel", "match_duration", "candidates", "note"):
                setattr(s, k, getattr(o, k))
            s.status = "matched" if o.status in ("matched", "done") or o.pinned else o.status
            n += 1
    return n
