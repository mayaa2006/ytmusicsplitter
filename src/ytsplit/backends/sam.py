"""Text-prompted "separate anything" backend using Meta's SAM-Audio (open weights).

Used for instruments that no dedicated stem model covers - synths, strings, brass, organ,
specific voices ("female singing", "man speaking"), sound effects, etc.

Install:  pip install git+https://github.com/facebookresearch/sam-audio
Weights are gated on Hugging Face: accept the licence at https://huggingface.co/facebook/sam-audio-large
then `hf auth login` (or set HF_TOKEN).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .. import audio

log = logging.getLogger(__name__)


def available() -> bool:
    try:
        import sam_audio  # noqa: F401

        return True
    except ImportError:
        return False


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SAMAudioBackend:
    def __init__(
        self,
        model_name: str = "facebook/sam-audio-large",
        chunk_seconds: float = 30.0,
        overlap_seconds: float = 2.0,
        stereo: bool = True,
        reranking_candidates: int = 1,
        predict_spans: bool = False,
    ):
        if not available():
            raise RuntimeError(
                "SAM-Audio is not installed. Install with:\n"
                "  pip install git+https://github.com/facebookresearch/sam-audio\n"
                "and accept the model licence on Hugging Face (facebook/sam-audio-*), then `hf auth login`."
            )
        self.model_name = model_name
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.stereo = stereo
        self.reranking_candidates = reranking_candidates
        self.predict_spans = predict_spans
        self._model = None
        self._processor = None
        self._device = None

    def _load(self):
        if self._model is not None:
            return
        from sam_audio import SAMAudio, SAMAudioProcessor

        self._device = _device()
        log.info("Loading %s on %s", self.model_name, self._device)
        self._model = SAMAudio.from_pretrained(self.model_name).eval().to(self._device)
        self._processor = SAMAudioProcessor.from_pretrained(self.model_name)

    @property
    def sample_rate(self) -> int:
        self._load()
        return int(self._processor.audio_sampling_rate)

    def _separate_chunk(self, chunk: np.ndarray, description: str) -> tuple[np.ndarray, np.ndarray]:
        """chunk: (frames, channels) at model SR -> (target, residual) same shape."""
        import torch

        channels = [chunk[:, c] for c in range(chunk.shape[1])]
        tensors = [torch.from_numpy(np.ascontiguousarray(ch)).float().unsqueeze(0) for ch in channels]
        batch = self._processor(audios=tensors, descriptions=[description] * len(tensors)).to(self._device)
        with torch.inference_mode():
            res = self._model.separate(
                batch, predict_spans=self.predict_spans, reranking_candidates=self.reranking_candidates
            )

        def collect(seq) -> np.ndarray:
            outs = []
            for t in seq:
                t = t.detach().float().cpu().reshape(-1).numpy()
                outs.append(t)
            n = min(len(o) for o in outs)
            return np.stack([o[:n] for o in outs], axis=1)

        return collect(res.target), collect(res.residual)

    def separate(self, input_wav: Path, description: str, out_target: Path, out_residual: Path | None = None) -> Path:
        self._load()
        sr = self.sample_rate
        data, in_sr = audio.read(input_wav)
        if not self.stereo or data.shape[1] == 1:
            data = data.mean(axis=1, keepdims=True)
        data = audio.resample(data, in_sr, sr)

        n = len(data)
        chunk = int(self.chunk_seconds * sr)
        ov = min(int(self.overlap_seconds * sr), chunk // 4)
        target = np.zeros_like(data)
        resid = np.zeros_like(data)
        weight = np.zeros((n, 1), dtype=np.float32)

        start = 0
        while start < n:
            end = min(n, start + chunk)
            t, r = self._separate_chunk(data[start:end], description)
            length = min(len(t), end - start)
            w = np.ones((length, 1), dtype=np.float32)
            if ov and start > 0:
                w[:ov, 0] = np.linspace(0, 1, ov, dtype=np.float32)
            if ov and end < n:
                w[-ov:, 0] = np.minimum(w[-ov:, 0], np.linspace(1, 0, ov, dtype=np.float32))
            target[start : start + length] += t[:length] * w
            resid[start : start + length] += r[:length] * w
            weight[start : start + length] += w
            if end >= n:
                break
            start = end - ov

        weight[weight == 0] = 1
        target /= weight
        resid /= weight
        audio.write(out_target, target, sr)
        if out_residual is not None:
            audio.write(out_residual, resid, sr)
        return out_target
