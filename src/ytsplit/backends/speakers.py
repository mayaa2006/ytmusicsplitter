"""Splitting voices from each other.

Two complementary approaches:

* ``separate_two`` - neural speech separation with MossFormer2 (ClearerVoice-Studio). Handles
  two *overlapping* voices (duets, crosstalk). Works at 16 kHz.
* ``diarize`` - pyannote speaker diarization ("who speaks when"), then each speaker gets
  their own full-quality track with the other speakers muted. Handles any number of
  speakers, best for podcasts/interviews/dialogue where people take turns.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from .. import audio

log = logging.getLogger(__name__)


class SpeakerSeparator:
    """MossFormer2 2-speaker separation."""

    SR = 16000

    def __init__(self, model_name: str = "MossFormer2_SS_16K", chunk_seconds: float = 60.0):
        try:
            from clearvoice import ClearVoice
        except ImportError as e:
            raise RuntimeError("Speaker separation needs ClearerVoice: pip install clearvoice") from e
        self._cv = ClearVoice(task="speech_separation", model_names=[model_name])
        self.chunk_seconds = chunk_seconds

    def separate_two(self, input_wav: Path, out_dir: Path, prefix: str = "speaker", overlap_seconds: float = 2.0) -> list[Path]:
        data, sr = audio.read(input_wav)
        mono = audio.resample(data.mean(axis=1, keepdims=True), sr, self.SR)[:, 0]
        n = len(mono)
        chunk = int(self.chunk_seconds * self.SR)
        ov = min(int(overlap_seconds * self.SR), chunk // 4)
        out: np.ndarray | None = None  # (spk, n)
        start = 0
        while start < n:
            end = min(n, start + chunk)
            seg = mono[start:end]
            res = np.asarray(self._cv(seg[None, :].astype(np.float32)))  # (spk, 1, T)
            res = res.reshape(res.shape[0], -1)[:, : len(seg)]
            if len(seg) > res.shape[1]:
                res = np.pad(res, ((0, 0), (0, len(seg) - res.shape[1])))
            # normalise each speaker's level per chunk (separation output scale is arbitrary)
            res = res / (np.max(np.abs(res), axis=1, keepdims=True) + 1e-8) * 0.9
            if out is None:
                out = np.zeros((res.shape[0], n), dtype=np.float32)
                out[:, start:end] = res
            else:
                k = min(ov, end - start)
                if res.shape[0] == 2 and k > 0:
                    # keep speaker identity consistent: compare the overlap region with the
                    # previous chunk's output for the same samples, swap if that matches better
                    prev = out[:, start : start + k]
                    cur = res[:, :k]
                    keep = abs(np.dot(prev[0], cur[0])) + abs(np.dot(prev[1], cur[1]))
                    swap = abs(np.dot(prev[0], cur[1])) + abs(np.dot(prev[1], cur[0]))
                    if swap > keep:
                        res = res[::-1]
                fade_in = np.linspace(0, 1, k, dtype=np.float32)
                out[:, start : start + k] = out[:, start : start + k] * (1 - fade_in) + res[:, :k] * fade_in
                out[:, start + k : end] = res[:, k:]
            if end >= n:
                break
            start = end - ov
        paths = []
        for i in range(0 if out is None else out.shape[0]):
            paths.append(audio.write(out_dir / f"{prefix}_{i + 1}.wav", out[i][:, None], self.SR))
        return paths


class Diarizer:
    """pyannote speaker diarization -> one track per speaker (others muted)."""

    def __init__(self, model_name: str, token: str | None = None, num_speakers: int | None = None):
        try:
            from pyannote.audio import Pipeline
        except ImportError as e:
            raise RuntimeError("Diarization needs pyannote: pip install pyannote.audio") from e
        import torch

        token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        try:
            pipe = Pipeline.from_pretrained(model_name, token=token)
        except TypeError:  # pyannote < 4 used use_auth_token
            pipe = Pipeline.from_pretrained(model_name, use_auth_token=token)
        if pipe is None:
            raise RuntimeError(
                f"Could not load {model_name}. Accept its licence on Hugging Face and set HF_TOKEN."
            )
        if torch.cuda.is_available():
            pipe.to(torch.device("cuda"))
        self.pipe = pipe
        self.num_speakers = num_speakers

    def _turns(self, wav: Path) -> list[tuple[float, float, str]]:
        kwargs = {"num_speakers": self.num_speakers} if self.num_speakers else {}
        out = self.pipe(str(wav), **kwargs)
        ann = getattr(out, "speaker_diarization", out)  # pyannote 4 returns a DiarizeOutput
        turns = []
        if hasattr(ann, "itertracks"):
            for seg, _, spk in ann.itertracks(yield_label=True):
                turns.append((float(seg.start), float(seg.end), str(spk)))
        else:
            for seg, spk in ann:
                turns.append((float(seg.start), float(seg.end), str(spk)))
        return turns

    def diarize(self, input_wav: Path, out_dir: Path, prefix: str = "speaker", fade_ms: float = 15.0) -> list[Path]:
        turns = self._turns(input_wav)
        data, sr = audio.read(input_wav)
        speakers = sorted({s for _, _, s in turns})
        fade = max(1, int(sr * fade_ms / 1000))
        paths = []
        for idx, spk in enumerate(speakers, start=1):
            mask = np.zeros(len(data), dtype=np.float32)
            for start, end, s in turns:
                if s != spk:
                    continue
                a, b = int(start * sr), min(len(data), int(end * sr))
                if b <= a:
                    continue
                mask[a:b] = 1.0
            # smooth edges to avoid clicks
            kernel = np.ones(fade, dtype=np.float32) / fade
            mask = np.convolve(mask, kernel, mode="same")
            paths.append(audio.write(out_dir / f"{prefix}_{idx}.wav", data * mask[:, None], sr))
        return paths
