"""The separation pipeline: one media file in, a folder of stems out."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import __version__, audio
from .download import Track, safe_filename
from .models import (
    DIARIZATION_MODEL,
    EXTRA_PROMPTS,
    SAM_AUDIO_MODELS,
    SPEAKER_SEPARATION_MODEL,
    STAGES,
)

log = logging.getLogger(__name__)


@dataclass
class Options:
    quality: str = "balanced"  # fast | balanced | best
    instruments: bool = False  # drums / bass / guitar / piano / other
    drum_kit: bool = False  # kick / snare / toms / hihat / ride / crash
    woodwinds: bool = False
    instruments_by_name: list[str] = field(default_factory=list)  # Mega-53 stems, e.g. ["synth", "piano"]
    extra: list[str] = field(default_factory=list)  # text prompts -> SAM-Audio
    extra_source: str = "auto"  # auto | mix | instrumental | other
    # voices
    lead_backing: bool = False
    gender: bool = False
    speakers: bool = False  # MossFormer2 2-speaker separation
    diarize: bool = False  # pyannote N-speaker split
    num_speakers: int | None = None
    voice_prompts: list[str] = field(default_factory=list)  # SAM-Audio prompts on the vocal stem
    dereverb: bool = False
    # output
    output_format: str = "flac"
    sample_rate: int = 44100
    keep_source: bool = False
    drop_silent: bool = True
    model_overrides: dict[str, str] = field(default_factory=dict)
    sam_model: str | None = None
    sam_stereo: bool = True
    sam_candidates: int = 1
    hf_token: str | None = None

    def model(self, stage: str) -> str:
        return self.model_overrides.get(stage) or STAGES[stage].model_for(self.quality)

    def fingerprint(self) -> dict:
        d = asdict(self)
        d.pop("hf_token", None)
        return d


class Cancelled(Exception):
    """Raised inside the pipeline when the user pressed Stop."""


@dataclass
class Result:
    track: Track
    out_dir: Path
    files: dict[str, Path]
    seconds: float
    skipped: bool = False


class Pipeline:
    def __init__(
        self,
        options: Options,
        model_dir: Path,
        verbose: bool = False,
        keep_temp: bool = False,
        progress=None,
        cancel_event=None,
    ):
        """``progress(step_label, step_index, total_steps)`` is called before each step;
        ``cancel_event`` (threading.Event) makes the pipeline stop between steps."""
        from .backends.uvr import UVRBackend

        self.progress = progress
        self.cancel_event = cancel_event
        self._step = 0
        self.opt = options
        self.model_dir = Path(model_dir)
        self.verbose = verbose
        self.keep_temp = keep_temp
        self.uvr = UVRBackend(self.model_dir / "uvr", verbose=verbose)
        self._sam = None
        self._spk = None
        self._diar = None

    # ------------------------------------------------------------------ lazy backends
    @property
    def sam(self):
        if self._sam is None:
            from .backends.sam import SAMAudioBackend

            name = self.opt.sam_model or SAM_AUDIO_MODELS.get(self.opt.quality, SAM_AUDIO_MODELS["balanced"])
            self._sam = SAMAudioBackend(
                model_name=name, stereo=self.opt.sam_stereo, reranking_candidates=self.opt.sam_candidates
            )
        return self._sam

    @property
    def spk(self):
        if self._spk is None:
            from .backends.speakers import SpeakerSeparator

            self._spk = SpeakerSeparator(self.opt.model_overrides.get("speakers", SPEAKER_SEPARATION_MODEL))
        return self._spk

    @property
    def diar(self):
        if self._diar is None:
            from .backends.speakers import Diarizer

            self._diar = Diarizer(
                self.opt.model_overrides.get("diarize", DIARIZATION_MODEL),
                token=self.opt.hf_token,
                num_speakers=self.opt.num_speakers,
            )
        return self._diar

    # ------------------------------------------------------------------ progress
    STEP_LABELS = {
        "vocals": "Separating vocals and music",
        "instruments": "Splitting instruments",
        "drumkit": "Splitting drum kit",
        "woodwinds": "Extracting woodwinds",
        "karaoke": "Splitting lead and backing vocals",
        "gender": "Splitting male and female voices",
        "dereverb": "Removing reverb from vocals",
        "speakers": "Separating overlapping voices",
        "diarize": "Finding each speaker",
        "sam": "Extracting",
        "mega53": "Extracting",
        "encode": "Saving files",
    }

    def total_steps(self) -> int:
        o = self.opt
        n = 2  # vocals + encode
        n += bool(o.instruments or o.drum_kit or o.instruments_by_name) + bool(o.drum_kit) + o.woodwinds + o.dereverb
        n += o.lead_backing + o.gender + o.speakers + o.diarize
        n += len(o.extra) + len(o.voice_prompts) + len(o.instruments_by_name)
        return n

    def _tick(self, key: str, detail: str = "") -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise Cancelled()
        self._step += 1
        if self.progress:
            label = self.STEP_LABELS.get(key, key)
            self.progress(f"{label} {detail}".strip(), self._step, self.total_steps())

    # ------------------------------------------------------------------ helpers
    def _stage(self, stage: str, src: Path, work: Path) -> dict[str, Path]:
        """Run a UVR-family stage and rename stems according to the stage's stem map."""
        spec = STAGES[stage]
        model = self.opt.model(stage)
        self._tick(stage)
        log.info("  [%s] %s", stage, model)
        raw = self.uvr.separate(model, src, work)
        out: dict[str, Path] = {}
        for name, path in raw.items():
            if name in spec.stem_map:
                mapped = spec.stem_map[name]
                if mapped is None:
                    continue
            else:
                mapped = name.replace(" ", "_")
            if mapped in out:  # e.g. both "other" and "instrumental" -> keep first
                continue
            out[mapped] = path
        return out

    @staticmethod
    def _mix(paths: list[Path], dst: Path) -> Path:
        """Sum several stems (same sample rate) into one file."""
        total, sr = audio.read(paths[0])
        for p in paths[1:]:
            x, sr_x = audio.read(p)
            x = audio.resample(x, sr_x, sr)
            n = min(len(total), len(x))
            total = total[:n] + x[:n]
        return audio.write(dst, total, sr)

    @staticmethod
    def _residual(mix: Path, minus: Path, dst: Path) -> Path:
        a, sr = audio.read(mix)
        b, sr_b = audio.read(minus)
        b = audio.resample(b, sr_b, sr)
        n = min(len(a), len(b))
        if b.shape[1] != a.shape[1]:
            b = np.repeat(b.mean(axis=1, keepdims=True), a.shape[1], axis=1)
        return audio.write(dst, a[:n] - b[:n], sr)

    def output_dir_for(self, track: Track, out_root: Path) -> Path:
        name = safe_filename(track.display_name)
        if track.track_id:
            name = f"{name} [{track.track_id}]"
        return Path(out_root) / name

    def is_done(self, track: Track, out_root: Path) -> bool:
        return self.is_done_dir(self.output_dir_for(track, out_root))

    def is_done_dir(self, out_dir: Path) -> bool:
        """True if ``out_dir`` holds a complete result made with the current options."""
        manifest = Path(out_dir) / "manifest.json"
        if not manifest.exists():
            return False
        try:
            data = json.loads(manifest.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        if data.get("options") != json.loads(json.dumps(self.opt.fingerprint())):
            return False
        return all((manifest.parent / f).exists() for f in data.get("files", {}).values())

    # ------------------------------------------------------------------ main entry
    def process(self, track: Track, out_root: Path, force: bool = False) -> Result:
        t0 = time.time()
        out_dir = self.output_dir_for(track, out_root)
        if not force and self.is_done(track, out_root):
            log.info("Skipping (already done): %s", track.display_name)
            return Result(track, out_dir, {}, 0.0, skipped=True)
        if track.path is None:
            raise ValueError("Track has not been downloaded")

        work_root = Path(out_root) / ".work"
        work_root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=safe_filename(track.track_id or "job") + "_", dir=work_root))
        self._step = 0
        try:
            files = self._run(track, work)
            self._tick("encode")
            written = self._write_outputs(track, files, out_dir)
        finally:
            if not self.keep_temp:
                shutil.rmtree(work, ignore_errors=True)
                try:
                    work_root.rmdir()  # only succeeds when empty
                except OSError:
                    pass
        return Result(track, out_dir, written, time.time() - t0)

    def _run(self, track: Track, work: Path) -> dict[str, Path]:
        """Returns {relative output name (no extension): intermediate wav}."""
        o = self.opt
        mix = audio.to_wav(track.path, work / "input.wav", sample_rate=44100, channels=2)
        files: dict[str, Path] = {}
        if o.keep_source:
            files["original"] = mix

        # -- 1. vocals / instrumental -------------------------------------------------------
        vs = self._stage("vocals", mix, work)
        if "vocals" not in vs:
            raise RuntimeError(f"Vocal model returned stems {list(vs)} without 'vocals'")
        vocals = vs["vocals"]
        instrumental = vs.get("instrumental") or self._residual(mix, vocals, work / "instrumental.wav")
        files["vocals"] = vocals
        files["instrumental"] = instrumental

        # -- 2. instruments -----------------------------------------------------------------
        other = None
        inst: dict[str, Path] = {}
        if o.instruments or o.drum_kit or o.instruments_by_name:
            inst = self._stage("instruments", instrumental, work)
            if o.instruments or o.drum_kit:  # otherwise it's only used to route the extra instruments
                for name, p in inst.items():
                    files[f"instruments/{name}"] = p
            other = inst.get("other")
            if o.drum_kit and "drums" in inst:
                for name, p in self._stage("drumkit", inst["drums"], work).items():
                    files[f"drums/{name}"] = p

        if o.woodwinds:
            for name, p in self._stage("woodwinds", other or instrumental, work).items():
                files[f"instruments/{name}"] = p

        # -- 2b. single instruments by name (community Mega-53 models, no login) -------------------
        if o.instruments_by_name:
            from .models import MEGA53_DEFAULT_SOURCE, MEGA53_SOURCES, MEGA53_STEMS

            mixes: dict[tuple[str, ...], Path] = {}
            for stem in o.instruments_by_name:
                self._tick("mega53", MEGA53_STEMS.get(stem, stem).lower())
                parts = tuple(p for p in MEGA53_SOURCES.get(stem, MEGA53_DEFAULT_SOURCE) if p in inst)
                if not parts:
                    src = instrumental
                elif len(parts) == 1:
                    src = inst[parts[0]]
                else:
                    if parts not in mixes:
                        mixes[parts] = self._mix([inst[p] for p in parts], work / f"pool_{'_'.join(parts)}.wav")
                    src = mixes[parts]
                log.info("  [mega53] %s (from %s)", stem, "+".join(parts) or "instrumental")
                out = self.uvr.separate(f"mega53:{stem}", src, work)
                target = out.get(stem) or out.get(stem.replace("-", " ")) or next(
                    (p for k, p in out.items() if k != "other"), None)
                if target is not None:
                    files[f"extra/{stem.replace('-', '_')}"] = target

        # -- 3. text-prompted extras (synth, strings, brass, ...) ------------------------------
        if o.extra:
            src = {"mix": mix, "instrumental": instrumental, "other": other or instrumental}.get(
                o.extra_source, other or instrumental
            )
            for label in o.extra:
                prompt = EXTRA_PROMPTS.get(label.lower(), label)
                name = safe_filename(label.lower().replace(" ", "_"))
                self._tick("sam", label)
                log.info("  [sam-audio] %r from %s", prompt, src.stem)
                files[f"extra/{name}"] = self.sam.separate(src, prompt, work / f"extra_{name}.wav")

        # -- 4. voices ---------------------------------------------------------------------
        voice_src = vocals
        if o.dereverb:
            dr = self._stage("dereverb", vocals, work)
            if "vocals_dry" in dr:
                files["voices/vocals_dry"] = dr["vocals_dry"]
                voice_src = dr["vocals_dry"]

        lead = None
        if o.lead_backing:
            kb = self._stage("karaoke", voice_src, work)
            for name, p in kb.items():
                files[f"voices/{name}"] = p
            lead = kb.get("lead_vocals")
        if o.gender:
            for name, p in self._stage("gender", voice_src, work).items():
                files[f"voices/{name}"] = p
        if o.speakers:
            self._tick("speakers")
            log.info("  [speakers] %s", SPEAKER_SEPARATION_MODEL)
            spk_dir = work / "speakers"
            for p in self.spk.separate_two(lead or voice_src, spk_dir, prefix="speaker"):
                files[f"voices/{p.stem}"] = p
        if o.diarize:
            self._tick("diarize")
            log.info("  [diarize] %s", DIARIZATION_MODEL)
            d_dir = work / "diarize"
            for p in self.diar.diarize(voice_src, d_dir, prefix="diarized_speaker"):
                files[f"voices/{p.stem}"] = p
        for label in o.voice_prompts:
            name = safe_filename(label.lower().replace(" ", "_"))
            self._tick("sam", label)
            log.info("  [sam-audio] voice %r", label)
            files[f"voices/{name}"] = self.sam.separate(voice_src, label, work / f"voice_{name}.wav")

        return files

    def _write_outputs(self, track: Track, files: dict[str, Path], out_dir: Path) -> dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}
        silent: list[str] = []
        for rel, src in files.items():
            if self.opt.drop_silent and rel != "original" and audio.is_silent(src):
                silent.append(rel)
                continue
            meta = {
                "title": f"{track.title or track.display_name} ({rel.split('/')[-1].replace('_', ' ')})",
                "artist": track.artist,
                "album": track.album,
                "comment": f"Separated by ytsplit from {track.source}",
            }
            dst = audio.encode(src, out_dir / rel, self.opt.output_format, meta, sample_rate=self.opt.sample_rate)
            written[rel] = dst
        manifest = {
            "ytsplit_version": __version__,
            "source": track.source,
            "title": track.title,
            "artist": track.artist,
            "album": track.album,
            "id": track.track_id,
            "extractor": track.extractor,
            "duration": track.duration,
            "options": self.opt.fingerprint(),
            "models": self._models_used(),
            "files": {k: str(v.relative_to(out_dir)) for k, v in written.items()},
            "dropped_silent": silent,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return written

    def _models_used(self) -> dict[str, str]:
        o = self.opt
        used = {"vocals": o.model("vocals")}
        if o.instruments or o.drum_kit or o.instruments_by_name:
            used["instruments"] = o.model("instruments")
        if o.drum_kit:
            used["drumkit"] = o.model("drumkit")
        if o.woodwinds:
            used["woodwinds"] = o.model("woodwinds")
        if o.dereverb:
            used["dereverb"] = o.model("dereverb")
        if o.lead_backing:
            used["karaoke"] = o.model("karaoke")
        if o.gender:
            used["gender"] = o.model("gender")
        if o.speakers:
            used["speakers"] = SPEAKER_SEPARATION_MODEL
        if o.diarize:
            used["diarize"] = DIARIZATION_MODEL
        if o.instruments_by_name:
            used["instruments_by_name"] = "MVSep Mega 53 Stems (BS-RoFormer, ZFTurbo): " + ", ".join(o.instruments_by_name)
        if o.extra or o.voice_prompts:
            used["sam_audio"] = o.sam_model or SAM_AUDIO_MODELS.get(o.quality, SAM_AUDIO_MODELS["balanced"])
        return used
