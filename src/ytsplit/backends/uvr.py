"""Backend for RoFormer / MDX / MDX23C / Demucs / VR models via ``audio-separator``.

audio-separator bundles the whole UVR model zoo (BS-RoFormer, Mel-Band RoFormer, MDX23C,
Demucs v4, VR arch) and downloads checkpoints on demand.
"""

from __future__ import annotations

import gc
import logging
import re
import shutil
import tempfile
import urllib.request
from collections import OrderedDict
from pathlib import Path

log = logging.getLogger(__name__)

_STEM_RE = re.compile(r"_\(([^()]+)\)(?:_[^()]*)?$")


def parse_stem_name(filename: str) -> str | None:
    """Extract the stem name from audio-separator's default output filename.

    ``song_(Vocals)_model_bs_roformer.wav`` -> ``vocals``
    """
    m = _STEM_RE.search(Path(filename).stem)
    return m.group(1).strip().lower() if m else None


class UVRBackend:
    """Keeps a small LRU cache of loaded models so batch jobs don't reload weights per track."""

    def __init__(self, model_dir: Path, max_loaded: int = 2, verbose: bool = False, use_autocast: bool = True):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.max_loaded = max(1, max_loaded)
        self.verbose = verbose
        self.use_autocast = use_autocast
        self._cache: OrderedDict[str, object] = OrderedDict()

    # ------------------------------------------------------------------ custom models
    def _fetch(self, url: str, dst: Path) -> Path:
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        log.info("Downloading %s", dst.name)
        tmp = dst.with_suffix(dst.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "ytsplit"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp.replace(dst)
        return dst

    def _custom_files(self, model: str) -> tuple[Path, Path, str] | None:
        """Resolve "mega53:<stem>" to local (checkpoint, yaml, friendly name), downloading if needed."""
        if not model.startswith("mega53:"):
            return None
        from ..models import MEGA53_REPO, MEGA53_STEMS, mega53_files

        stem = model.split(":", 1)[1]
        if stem not in MEGA53_STEMS:
            raise ValueError(f"Unknown instrument {stem!r}; choose from {', '.join(sorted(MEGA53_STEMS))}")
        ckpt_name, yaml_name = mega53_files(stem)
        d = self.model_dir / "mega53"
        d.mkdir(parents=True, exist_ok=True)
        ckpt = self._fetch(f"{MEGA53_REPO}/{ckpt_name}", d / ckpt_name)
        yml = self._fetch(f"{MEGA53_REPO}/{yaml_name}", d / yaml_name)
        return ckpt, yml, f"MVSep Mega 53 ({MEGA53_STEMS[stem]})"

    # ------------------------------------------------------------------ model handling
    def _make_separator(self, model: str):
        try:
            from audio_separator.separator import Separator
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("audio-separator is not installed: pip install 'audio-separator[gpu]' (or [cpu])") from e

        import torch

        kwargs = dict(
            log_level=logging.INFO if self.verbose else logging.WARNING,
            model_file_dir=str(self.model_dir),
            output_dir=tempfile.gettempdir(),
            output_format="WAV",
            use_autocast=self.use_autocast and torch.cuda.is_available(),
        )
        custom = self._custom_files(model)
        if custom is not None:
            ckpt, yml, friendly = custom
            sep = Separator(**kwargs)
            # audio-separator only knows its built-in list; hand it our local files directly.
            sep.download_model_files = lambda _name, _c=ckpt, _y=yml, _f=friendly: (
                _c.name, "MDXC", _f, str(_c), str(_y))
            sep.load_model(model_filename=ckpt.name)
        elif model.startswith("preset:"):
            sep = Separator(ensemble_preset=model.split(":", 1)[1], **kwargs)
            sep.load_model()
        else:
            sep = Separator(**kwargs)
            sep.load_model(model_filename=model)
        return sep

    def _get(self, model: str):
        if model in self._cache:
            self._cache.move_to_end(model)
            return self._cache[model]
        while len(self._cache) >= self.max_loaded:
            old, _ = self._cache.popitem(last=False)
            log.debug("Unloading model %s", old)
            self._free()
        log.info("Loading model %s", model)
        sep = self._make_separator(model)
        self._cache[model] = sep
        return sep

    @staticmethod
    def _free():
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    def unload_all(self):
        self._cache.clear()
        self._free()

    # ------------------------------------------------------------------ separation
    def separate(self, model: str, input_wav: Path, work_dir: Path) -> dict[str, Path]:
        """Run ``model`` on ``input_wav``; returns {lower-case stem name: wav path}."""
        sep = self._get(model)
        out_dir = Path(tempfile.mkdtemp(prefix="sep_", dir=work_dir))
        sep.output_dir = str(out_dir)
        if getattr(sep, "model_instance", None) is not None:
            sep.model_instance.output_dir = str(out_dir)

        files = sep.separate(str(input_wav))
        stems: dict[str, Path] = {}
        for f in files:
            p = Path(f)
            if not p.is_absolute():
                p = out_dir / p
            if not p.exists():  # some versions return names relative to cwd
                cand = out_dir / Path(f).name
                p = cand if cand.exists() else p
            name = parse_stem_name(p.name)
            if name is None:
                log.warning("Could not determine stem name for %s; keeping file name", p.name)
                name = p.stem.lower()
            stems[name] = p
        if not stems:
            raise RuntimeError(f"Model {model} produced no output for {input_wav}")
        return stems
