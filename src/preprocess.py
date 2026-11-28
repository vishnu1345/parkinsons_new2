"""Loudness normalisation, silence trimming, duration neutralisation and windowing."""
from __future__ import annotations

import warnings

import librosa
import numpy as np
import pyloudnorm as pyln

from . import config


def normalize_loudness(y: np.ndarray, sr: int = config.SR, target=config.TARGET_LUFS) -> np.ndarray:
    meter = pyln.Meter(sr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            lufs = meter.integrated_loudness(y.astype(np.float64))
        except Exception:
            lufs = -np.inf
    if not np.isfinite(lufs):  # fall back to RMS normalisation
        rms = np.sqrt(np.mean(y ** 2)) + 1e-12
        out = y * (10 ** (target / 20) / rms)
    else:
        out = y * (10 ** ((target - lufs) / 20))
    peak = np.max(np.abs(out)) if len(out) else 0
    if peak > config.PEAK_LIMIT:
        out = out * (config.PEAK_LIMIT / peak)
    return out.astype(np.float32)


def trim_silence(y: np.ndarray, top_db=config.TRIM_TOP_DB) -> np.ndarray:
    yt, _ = librosa.effects.trim(y, top_db=top_db, frame_length=1024, hop_length=256)
    return yt if len(yt) > 0 else y


def central_crop(y: np.ndarray, sr: int = config.SR, seconds=config.CROP_SECONDS) -> np.ndarray:
    n = int(round(seconds * sr))
    if len(y) <= n:
        return y
    start = (len(y) - n) // 2
    return y[start:start + n]


def window_starts(n_samples: int, sr: int = config.SR) -> list[int]:
    """Exactly N_WINDOWS evenly spaced 3 s windows (hop 1.5 s for a 6 s signal).

    For 3–6 s input the windows overlap more, so every recording still yields the
    same number of equally long windows. Shorter than 3 s -> one (shorter) window.
    """
    w = int(config.WIN_SECONDS * sr)
    if n_samples <= w:
        return [0]
    return [int(round(s)) for s in np.linspace(0, n_samples - w, config.N_WINDOWS)]


def make_windows(y: np.ndarray, sr: int = config.SR) -> list[np.ndarray]:
    w = int(config.WIN_SECONDS * sr)
    return [y[s:s + w] for s in window_starts(len(y), sr)]


def all_windows(y: np.ndarray, sr: int = config.SR) -> list[np.ndarray]:
    """Non-duration-neutralised windowing (used ONLY for the 'no mitigation' comparison)."""
    w, h = int(config.WIN_SECONDS * sr), int(config.HOP_SECONDS * sr)
    if len(y) <= w:
        return [y]
    return [y[s:s + w] for s in range(0, len(y) - w + 1, h)]


def preprocess(y: np.ndarray, sr: int = config.SR, crop: bool = True) -> np.ndarray:
    """trim -> central 6 s crop -> loudness normalisation (-23 LUFS, peak-limited)."""
    y = trim_silence(y)
    if crop:
        y = central_crop(y, sr)
    return normalize_loudness(y, sr)
