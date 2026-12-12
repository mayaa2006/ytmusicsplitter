"""Command line interface.

    ytsplit URL [URL ...] [options]      download + separate (default command)
    ytsplit download URL [URL ...]       only download audio
    ytsplit models                       show which model is used for what
    ytsplit project FILE                 rebuild a project's source files (Mixcraft .mx9,
                                         .txt list of file names, or a saved .json list)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from . import __version__

log = logging.getLogger("ytsplit")


def _default_model_dir() -> Path:
    env = os.environ.get("YTSPLIT_MODEL_DIR")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "ytsplit" / "models"


def _csv_list(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for v in values or []:
        out.extend(x.strip() for x in v.split(",") if x.strip())
    return out


def _add_download_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("downloading")
    g.add_argument("--download-dir", type=Path, default=Path("downloads"), help="where source audio is cached (default: ./downloads)")
    g.add_argument("--cookies", help="Netscape cookies.txt file (helps with age-restricted / members-only / bot checks)")
    g.add_argument("--cookies-from-browser", metavar="BROWSER[:PROFILE]", help="read cookies from your browser, e.g. chrome, firefox, edge, safari")
    g.add_argument("--archive", type=Path, help="yt-dlp download archive file; already-listed items are skipped")
    g.add_argument("--playlist-items", metavar="SPEC", help="yt-dlp playlist item selection, e.g. '1-10,15'")
    g.add_argument("--max", type=int, dest="max_items", help="process at most N items in total")
    g.add_argument("--rate-limit", help="max download rate, e.g. 2M")
    g.add_argument("--proxy", help="proxy URL for downloads")
    g.add_argument("-j", "--download-jobs", type=int, default=3, help="parallel downloads (default: 3)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ytsplit",
        description="Download videos/music from YouTube and 1000+ sites and split them into stems "
        "(vocals, instrumental, drums, bass, guitar, piano, synth, ..., individual voices) "
        "with state-of-the-art open-source models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  ytsplit "https://youtu.be/VIDEO"                          vocals + instrumental
  ytsplit URL --instruments                                 + drums, bass, guitar, piano, other
  ytsplit URL --all --extra synth,strings,brass             everything, incl. text-prompted stems
  ytsplit PLAYLIST_URL -q best --voices -f wav              whole playlist, lead/backing + male/female
  ytsplit urls.txt ~/Music/album/ --instruments --drums     batch from a list + local files
  ytsplit PODCAST_URL --diarize --num-speakers 3            one track per speaker
""",
    )
    p.add_argument("--version", action="version", version=f"ytsplit {__version__}")
    p.add_argument("inputs", nargs="+", help="URLs (videos, playlists, channels), local media files/dirs, or .txt lists of them")
    p.add_argument("-o", "--output", type=Path, default=Path("output"), help="output root directory (default: ./output)")
    p.add_argument("--model-dir", type=Path, default=_default_model_dir(), help="where model weights are cached")
    p.add_argument("-q", "--quality", choices=["fast", "balanced", "best"], default="balanced",
                   help="fast = light models (CPU-friendly), balanced = single SOTA RoFormer (default), best = ensembles")

    g = p.add_argument_group("instruments")
    g.add_argument("-i", "--instruments", action="store_true", help="split instrumental into drums, bass, guitar, piano, other")
    g.add_argument("--drums", dest="drum_kit", action="store_true", help="further split drums into kick, snare, toms, hihat, ride, crash (implies --instruments)")
    g.add_argument("--woodwinds", action="store_true", help="extract woodwinds with a dedicated model")
    g.add_argument("--instrument", action="append", metavar="NAMES",
                   help="comma-separated single instruments, no login needed: synth, piano, organ, strings, violin, "
                        "cello, brass, trumpet, saxophone, flute, electric-guitar, acoustic-guitar, ... "
                        "(see `ytsplit models` for all 41)")
    g.add_argument("--extra", action="append", metavar="NAMES",
                   help="comma-separated text-prompted stems via SAM-Audio, e.g. synth,strings,brass,organ,'tabla drums'")
    g.add_argument("--extra-source", choices=["auto", "mix", "instrumental", "other"], default="auto",
                   help="which stem the --extra prompts are applied to (auto: 'other' if --instruments else instrumental)")

    g = p.add_argument_group("voices")
    g.add_argument("--voices", action="store_true", help="shortcut for --lead-backing --gender")
    g.add_argument("--lead-backing", action="store_true", help="split lead vocal from backing vocals/harmonies")
    g.add_argument("--gender", action="store_true", help="split male and female voices")
    g.add_argument("--speakers", action="store_true", help="neural 2-voice separation (MossFormer2) - overlapping voices, duets")
    g.add_argument("--diarize", action="store_true", help="one track per speaker via pyannote diarization (needs HF token)")
    g.add_argument("--num-speakers", type=int, help="known number of speakers for --diarize")
    g.add_argument("--voice-prompt", action="append", metavar="TEXT", help="text-prompted voice extraction via SAM-Audio, e.g. 'female singing'")
    g.add_argument("--dereverb", action="store_true", help="also output a reverb-free vocal and use it for voice splitting")
    g.add_argument("--all", action="store_true", help="--instruments --drums --lead-backing --gender")

    g = p.add_argument_group("output")
    g.add_argument("-f", "--format", dest="output_format", choices=["flac", "wav", "mp3", "opus", "m4a"], default="flac")
    g.add_argument("--sample-rate", type=int, default=44100)
    g.add_argument("--keep-source", action="store_true", help="also save the original mix in the output folder")
    g.add_argument("--keep-silent", action="store_true", help="keep stems that came out silent")
    g.add_argument("--delete-downloads", action="store_true", help="delete downloaded source files after successful processing")

    g = p.add_argument_group("models / advanced")
    g.add_argument("--model", action="append", metavar="STAGE=MODEL", default=[],
                   help="override a stage's model (stages: vocals, instruments, drumkit, woodwinds, karaoke, gender, "
                        "dereverb, speakers, diarize). Use preset:NAME for audio-separator ensemble presets")
    g.add_argument("--sam-model", help="SAM-Audio checkpoint (default by quality: facebook/sam-audio-small / -large)")
    g.add_argument("--sam-mono", action="store_true", help="run SAM-Audio in mono (half the compute)")
    g.add_argument("--sam-candidates", type=int, default=1, help="SAM-Audio re-ranking candidates (higher = better, slower)")
    g.add_argument("--hf-token", default=None, help="Hugging Face token (or set HF_TOKEN) for gated models")
    g.add_argument("--force", action="store_true", help="re-process items that are already done")
    g.add_argument("--keep-temp", action="store_true", help="keep intermediate files (in OUTPUT/.work)")
    g.add_argument("-v", "--verbose", action="store_true")
    _add_download_args(p)
    return p


def build_download_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ytsplit download", description="Only download best-quality audio.")
    p.add_argument("inputs", nargs="+")
    p.add_argument("-v", "--verbose", action="store_true")
    _add_download_args(p)
    return p


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(message)s")
    for noisy in ("audio_separator", "urllib3", "httpx", "huggingface_hub", "numba", "matplotlib", "speechbrain"):
        logging.getLogger(noisy).setLevel(logging.INFO if verbose else logging.WARNING)


def _make_downloader(a):
    from .download import Downloader

    return Downloader(
        download_dir=a.download_dir,
        cookies=a.cookies,
        cookies_from_browser=a.cookies_from_browser,
        archive=a.archive,
        playlist_items=a.playlist_items,
        max_items=a.max_items,
        rate_limit=a.rate_limit,
        proxy=a.proxy,
        verbose=a.verbose,
    )


def options_from_args(a) -> "Options":
    from .pipeline import Options

    overrides = {}
    for m in a.model:
        if "=" not in m:
            raise SystemExit(f"--model expects STAGE=MODEL, got {m!r}")
        k, v = m.split("=", 1)
        overrides[k.strip()] = v.strip()
    extra = _csv_list(a.extra)
    instruments = a.instruments or a.drum_kit or a.all
    extra_source = a.extra_source
    if extra_source == "auto":
        extra_source = "other" if instruments else "instrumental"
    return Options(
        quality=a.quality,
        instruments=instruments,
        drum_kit=a.drum_kit or a.all,
        woodwinds=a.woodwinds,
        instruments_by_name=_instrument_list(a.instrument),
        extra=extra,
        extra_source=extra_source,
        lead_backing=a.lead_backing or a.voices or a.all,
        gender=a.gender or a.voices or a.all,
        speakers=a.speakers,
        diarize=a.diarize,
        num_speakers=a.num_speakers,
        voice_prompts=a.voice_prompt or [],
        dereverb=a.dereverb,
        output_format=a.output_format,
        sample_rate=a.sample_rate,
        keep_source=a.keep_source,
        drop_silent=not a.keep_silent,
        model_overrides=overrides,
        sam_model=a.sam_model,
        sam_stereo=not a.sam_mono,
        sam_candidates=a.sam_candidates,
        hf_token=a.hf_token,
    )


def _instrument_list(values) -> list[str]:
    from .models import MEGA53_STEMS

    out = []
    for name in _csv_list(values):
        key = name.lower().replace(" ", "-").replace("_", "-")
        key = {"bowed-strings": "bowed_strings", "sax": "saxophone", "synthesizer": "synth", "keyboard": "keys",
               "horn": "french-horn", "guitar": "electric-guitar"}.get(key, key)
        if key not in MEGA53_STEMS:
            raise SystemExit(f"Unknown instrument {name!r}. Available: {', '.join(sorted(MEGA53_STEMS))}")
        if key not in out:
            out.append(key)
    return out


# ---------------------------------------------------------------------- commands
def cmd_models() -> int:
    from .models import DIARIZATION_MODEL, SAM_AUDIO_MODELS, SPEAKER_SEPARATION_MODEL, STAGES

    print(f"{'stage':<12} {'fast':<44} {'balanced':<52} {'best'}")
    for name, spec in STAGES.items():
        print(f"{name:<12} {spec.model_for('fast'):<44} {spec.model_for('balanced'):<52} {spec.model_for('best')}")
        print(f"{'':<12} -> {spec.description}")
    print(f"{'sam-audio':<12} {SAM_AUDIO_MODELS['fast']:<44} {SAM_AUDIO_MODELS['balanced']:<52} {SAM_AUDIO_MODELS['best']}")
    print(f"{'':<12} -> any text-described instrument/voice (synth, strings, brass, 'female singing', ...)")
    from .models import MEGA53_GROUPS

    print(f"{'--instrument':<12} MVSep Mega 53 Stems single-instrument BS-RoFormer models (no login):")
    for group, stems in MEGA53_GROUPS.items():
        print(f"{'':<14}{group}: {', '.join(stems)}")
    print(f"{'speakers':<12} {SPEAKER_SEPARATION_MODEL}")
    print(f"{'diarize':<12} {DIARIZATION_MODEL}")
    print("\nFull list of audio-separator models usable with --model: audio-separator --list_models")
    return 0


def cmd_download(argv: list[str]) -> int:
    a = build_download_parser().parse_args(argv)
    _setup_logging(a.verbose)
    dl = _make_downloader(a)
    tracks = dl.enumerate(a.inputs)
    log.info("%d item(s) to download", len(tracks))
    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, a.download_jobs)) as ex:
        for t, fut in [(t, ex.submit(dl.download, t)) for t in tracks]:
            try:
                r = fut.result()
                log.info("✓ %s -> %s", r.display_name, r.path)
            except Exception as e:  # noqa: BLE001
                failed += 1
                log.error("✗ %s: %s", t.source, e)
    return 1 if failed else 0


def cmd_run(argv: list[str]) -> int:
    a = build_parser().parse_args(argv)
    _setup_logging(a.verbose)
    from .audio import require_ffmpeg
    from .pipeline import Pipeline

    require_ffmpeg()
    opts = options_from_args(a)
    if (opts.extra or opts.voice_prompts):
        from .backends import sam

        if not sam.available():
            log.error("--extra / --voice-prompt need SAM-Audio: pip install git+https://github.com/facebookresearch/sam-audio")
            return 2

    a.output.mkdir(parents=True, exist_ok=True)
    dl = _make_downloader(a)
    pipe = Pipeline(opts, model_dir=a.model_dir, verbose=a.verbose, keep_temp=a.keep_temp)
    index_path = a.output / ".ytsplit-index.json"
    try:
        index: dict[str, str] = json.loads(index_path.read_text())
    except (OSError, json.JSONDecodeError):
        index = {}

    log.info("Resolving inputs...")
    tracks = dl.enumerate(a.inputs)
    todo = []
    skipped = 0
    for t in tracks:
        prev = index.get(t.source)
        if not a.force and prev and pipe.is_done_dir(a.output / prev):
            skipped += 1
            continue
        todo.append(t)
    log.info("%d item(s) found, %d already done, %d to process", len(tracks), skipped, len(todo))

    done, failed = 0, [(src, f"input: {why}") for src, why in getattr(dl, "errors", [])]
    t_start = time.time()
    window = max(1, a.download_jobs) * 2  # how many downloads may run ahead of separation
    with ThreadPoolExecutor(max_workers=max(1, a.download_jobs)) as ex:
        pending: list[tuple[object, Future]] = []
        it = iter(todo)

        def refill():
            while len(pending) < window:
                try:
                    t = next(it)
                except StopIteration:
                    return
                pending.append((t, ex.submit(dl.download, t)))

        refill()
        n = 0
        while pending:
            t, fut = pending.pop(0)
            refill()
            n += 1
            try:
                track = fut.result()
            except Exception as e:  # noqa: BLE001
                log.error("[%d/%d] ✗ download failed: %s: %s", n, len(todo), t.source, e)
                failed.append((t.source, f"download: {e}"))
                continue
            log.info("[%d/%d] %s", n, len(todo), track.display_name)
            try:
                res = pipe.process(track, a.output, force=a.force)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001
                log.exception("[%d/%d] ✗ separation failed: %s", n, len(todo), e) if a.verbose else \
                    log.error("[%d/%d] ✗ separation failed: %s", n, len(todo), e)
                failed.append((track.source, f"separation: {e}"))
                continue
            index[track.source] = res.out_dir.name
            index_path.write_text(json.dumps(index, indent=1))
            if res.skipped:
                skipped += 1
            else:
                done += 1
                log.info("    ✓ %d stems in %.0fs -> %s", len(res.files), res.seconds, res.out_dir)
            if a.delete_downloads and track.extractor != "local" and track.path and track.path.exists():
                track.path.unlink()

    log.info("\nDone in %.0fs: %d processed, %d skipped, %d failed", time.time() - t_start, done, skipped, len(failed))
    if failed:
        fail_file = a.output / "failed.txt"
        fail_file.write_text("".join(f"{src}\n" for src, _ in failed))
        for src, why in failed:
            log.info("  ✗ %s (%s)", src, why)
        log.info("Failed inputs written to %s - re-run with: ytsplit %s ...", fail_file, fail_file)
        return 1
    stale = a.output / "failed.txt"
    if stale.exists() and stale.resolve() not in {Path(i).resolve() for i in a.inputs if not i.startswith("http")}:
        stale.unlink()
    elif stale.exists():
        stale.write_text("")  # it was our input; everything in it succeeded now
    return 0


def cmd_project(argv: list[str]) -> int:
    from . import project as pj

    p = argparse.ArgumentParser(
        prog="ytsplit project",
        description="Find, download and split every source file a project needs, saving each stem under the "
        "exact file name the project uses (e.g. '1_Lorde - Supercut (Audio)_(Vocals).wav'). With a Mixcraft "
        "project the exact length of each file is known, so the upload with the same length is picked and "
        "your clips stay in time.",
    )
    p.add_argument("file", type=Path, help="Mixcraft project (.mx9), .txt list of file names, or a saved .json list")
    p.add_argument("-o", "--output", type=Path, help="where to save the files (default: the project's own source "
                   "folder if it exists on this PC, else next to FILE)")
    p.add_argument("-q", "--quality", choices=["fast", "balanced", "best"], default="balanced")
    p.add_argument("--match-only", action="store_true", help="only find the videos and write the list; download nothing")
    p.add_argument("--accept-closest", action="store_true",
                   help="also use the closest video for songs where no upload with the same length was found")
    p.add_argument("--no-reuse", action="store_true", help=f"ignore links saved by an earlier run ({pj.MATCHES_FILE})")
    p.add_argument("--force", action="store_true", help="redo files that already exist")
    p.add_argument("--model-dir", type=Path, default=_default_model_dir())
    p.add_argument("--download-dir", type=Path, default=None, help="where source audio is cached")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    _setup_logging(a.verbose)

    plist = pj.load(a.file)
    out = a.output or pj.default_output_dir(plist)
    log.info("%s: %d files from %d songs -> %s", a.file.name, len(plist.files), len(plist.sources), out)
    for f, why in plist.skipped:
        log.info("  (skipping %s: %s)", f, why)
    if not a.no_reuse and (n := pj.reuse_matches(plist, out)):
        log.info("Re-using %d link(s) chosen in an earlier run", n)

    todo = [s for s in plist.sources if a.force or not pj.outputs_exist(s, out)]
    for s in plist.sources:
        if s not in todo:
            s.status, s.note = "done", "already there"
    log.info("\nFinding videos (%d to look up)...", sum(1 for s in todo if not s.url))
    fails = 0
    for i, s in enumerate(todo, 1):
        if not s.url:
            if fails >= 3:
                s.status, s.note = "review", "not searched (YouTube search kept failing)"
                continue
            pj.match(s)
            fails = fails + 1 if s.note.startswith("Search failed") else 0
        mark = {"matched": "✓", "review": "?"}.get(s.status, "✗")
        if s.url:
            d = f"{s.delta:+.1f}s" if s.delta is not None else "length ?"
            log.info("[%d/%d] %s %s\n        -> %s [%s] (%s) %s", i, len(todo), mark, s.query, s.match_title or "-",
                     s.match_channel or "-", d, s.url)
        else:
            log.info("[%d/%d] %s %s", i, len(todo), mark, s.query)
        if s.status == "review":
            log.info("        ! %s", s.note)
    if fails >= 3:
        log.error("YouTube search failed 3 times in a row; stopped searching. Check your connection and run again.")
    out.mkdir(parents=True, exist_ok=True)
    saved = plist.save(out / pj.MATCHES_FILE)
    log.info("\nMatches saved to %s (edit 'url' and set 'pinned': true to override a match)", saved)
    if a.match_only:
        return 0

    from .audio import require_ffmpeg

    require_ffmpeg()
    runner = pj.Runner(out, a.model_dir, a.download_dir or out / ".ytsplit-downloads", quality=a.quality,
                       verbose=a.verbose,
                       progress=lambda s, text, frac: log.debug("%s: %s", s.name if s else "", text))
    t0 = time.time()
    for i, s in enumerate(todo, 1):
        if s.status == "review" and not a.accept_closest:
            log.info("[%d/%d] skipped (needs a match): %s", i, len(todo), s.query)
            s.status = "review"
            continue
        log.info("[%d/%d] %s", i, len(todo), s.query)
        runner.run(s, force=a.force)
        log.info("        %s %s", "✓" if s.status == "done" else "✗", s.note)
        plist.save(out / pj.MATCHES_FILE)
    missing = pj.write_report(plist, out)
    done = sum(s.status == "done" for s in plist.sources)
    log.info("\nFinished in %.0fs: %d/%d songs done.", time.time() - t0, done, len(plist.sources))
    if missing:
        log.info("Not made yet: see %s", missing)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "project":
        return cmd_project(argv[1:])
    if argv and argv[0] == "models":
        return cmd_models()
    if argv and argv[0] == "download":
        return cmd_download(argv[1:])
    if argv and argv[0] == "run":
        argv = argv[1:]
    try:
        return cmd_run(argv)
    except KeyboardInterrupt:
        log.error("Interrupted.")
        return 130
