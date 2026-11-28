"""Audio loading: any format -> mono float32 at 16 kHz.

Uses soundfile for WAV/FLAC/OGG and ffmpeg (argument list, never a shell string)
for everything else (m4a/AAC, opus, mp3, webm ...).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

from . import config


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ffmpeg_status() -> tuple[bool, str]:
    exe = find_ffmpeg()
    if exe is None:
        return False, ("ffmpeg was not found. Install it (macOS: `brew install ffmpeg`, "
                       "Ubuntu: `sudo apt install ffmpeg`) or `pip install imageio-ffmpeg`. "
                       "It is needed to decode m4a/opus/mp3 files.")
    return True, f"ffmpeg found: {exe}"


def _decode_ffmpeg(path: Path, sr: int) -> np.ndarray:
    exe = find_ffmpeg()
    if exe is None:
        raise RuntimeError(ffmpeg_status()[1])
    cmd = [exe, "-v", "error", "-nostdin", "-i", str(path),
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path.name}: {proc.stderr.decode(errors='ignore')[:300]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(path, sr: int = config.SR) -> np.ndarray:
    """Load any audio file as mono float32 at `sr` Hz."""
    path = Path(path)
    y = None
    try:
        data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = data.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr, res_type="soxr_hq")
    except Exception:
        y = _decode_ffmpeg(path, sr)
    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y)
    return y


def native_info(path) -> dict:
    """Native sample rate/duration (for the data table)."""
    path = Path(path)
    try:
        info = sf.info(str(path))
        return {"native_sr": info.samplerate, "channels": info.channels,
                "format": info.format, "duration_s": info.duration}
    except Exception:
        y = _decode_ffmpeg(path, 48000)
        return {"native_sr": None, "channels": None, "format": path.suffix.lstrip("."),
                "duration_s": len(y) / 48000}
