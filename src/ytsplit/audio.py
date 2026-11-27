"""Small audio helpers built on ffmpeg + soundfile."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

# Output format -> ffmpeg codec arguments
FORMATS: dict[str, list[str]] = {
    "wav": ["-c:a", "pcm_s24le"],
    "flac": ["-c:a", "flac", "-compression_level", "5"],
    "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
    "opus": ["-c:a", "libopus", "-b:a", "256k"],
    "m4a": ["-c:a", "aac", "-b:a", "320k"],
}


def require_ffmpeg() -> str:
    from .download import bundled_tool

    path = bundled_tool("ffmpeg") or shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg was not found on PATH. Install it (e.g. `apt install ffmpeg`, `brew install ffmpeg`).")
    return path


def _run_ffmpeg(args: list[str]) -> None:
    cmd = [require_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console flash on Windows
    proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=flags)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{proc.stderr.strip()}")


def to_wav(src: Path, dst: Path, sample_rate: int = 44100, channels: int = 2) -> Path:
    """Decode any audio/video file to a PCM WAV suitable for the separation models."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(["-i", str(src), "-vn", "-ac", str(channels), "-ar", str(sample_rate), "-c:a", "pcm_f32le", str(dst)])
    return dst


def encode(
    src: Path, dst_no_ext: Path, fmt: str, metadata: dict[str, str] | None = None, sample_rate: int | None = None
) -> Path:
    """Encode an intermediate WAV into the final output format."""
    if fmt not in FORMATS:
        raise ValueError(f"Unknown output format {fmt!r}; choose from {', '.join(FORMATS)}")
    dst = Path(f"{dst_no_ext}.{fmt}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta_args: list[str] = []
    for k, v in (metadata or {}).items():
        if v:
            meta_args += ["-metadata", f"{k}={v}"]
    sr_args = ["-ar", str(sample_rate)] if sample_rate else []
    if fmt == "opus" and sample_rate:
        sr_args = ["-ar", "48000"]  # opus only supports 48k
    _run_ffmpeg(["-i", str(src), "-vn", *sr_args, *FORMATS[fmt], *meta_args, str(dst)])
    return dst


def read(path: Path) -> tuple[np.ndarray, int]:
    """Read audio as float32 array shaped (frames, channels)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data, sr


def write(path: Path, data: np.ndarray, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.ndim == 1:
        data = data[:, None]
    sf.write(str(path), data, sr, subtype="FLOAT")
    return path


def is_silent(path: Path, threshold_db: float = -60.0) -> bool:
    """True if the track's peak level is below ``threshold_db`` dBFS."""
    data, _ = read(path)
    if data.size == 0:
        return True
    peak = float(np.max(np.abs(data)))
    return peak <= 10 ** (threshold_db / 20)


def resample(data: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Simple high-quality resampling via ffmpeg-free polyphase (scipy if present, else linear)."""
    if sr_from == sr_to:
        return data
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr_from, sr_to)
        return resample_poly(data, sr_to // g, sr_from // g, axis=0).astype(np.float32)
    except ImportError:  # pragma: no cover - scipy ships with audio-separator's deps
        n_out = int(round(len(data) * sr_to / sr_from))
        x_old = np.linspace(0, 1, len(data), endpoint=False)
        x_new = np.linspace(0, 1, n_out, endpoint=False)
        return np.stack([np.interp(x_new, x_old, data[:, c]) for c in range(data.shape[1])], axis=1).astype(np.float32)
