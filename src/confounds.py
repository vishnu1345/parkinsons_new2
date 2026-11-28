"""Confound handling: noise-floor matching, noise augmentation, audits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .preprocess import normalize_loudness
from .qc import _frame_db


def extract_noise(y: np.ndarray, sr: int = config.SR, min_seconds: float = 0.3) -> np.ndarray:
    """Background-noise samples from the non-speech (lowest-energy) frames of a recording.

    Frames below the 20th energy percentile are taken as non-speech; contiguous runs
    of >= 40 ms are concatenated with 5 ms cross-fades.
    """
    hop, frame = int(0.010 * sr), int(0.025 * sr)
    db = _frame_db(y, sr)
    thr = np.percentile(db, 20)
    mask = np.zeros(len(y), bool)
    for i, d in enumerate(db):
        if d <= thr:
            mask[i * hop: i * hop + frame] = True
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    segs = [y[s:e] for s, e in zip(starts, ends) if e - s >= int(0.04 * sr)]
    if not segs or sum(len(s) for s in segs) < min_seconds * sr:
        segs = [y[s:e] for s, e in zip(starts, ends) if e - s > 0]
    fade = int(0.005 * sr)
    out = []
    for s in segs:
        s = s.copy()
        if len(s) > 2 * fade:
            ramp = np.linspace(0, 1, fade)
            s[:fade] *= ramp
            s[-fade:] *= ramp[::-1]
        out.append(s)
    return np.concatenate(out).astype(np.float32)


def _tile(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    reps = int(np.ceil((n + len(noise)) / len(noise)))
    long = np.tile(noise, reps)
    off = int(rng.integers(0, len(noise)))
    return long[off:off + n]


def floor_db(y: np.ndarray, sr: int = config.SR) -> float:
    """Noise floor = 5th percentile of 25 ms frame energies (dB)."""
    return float(np.percentile(_frame_db(y, sr), 5))


def add_donor_noise(y: np.ndarray, noise: np.ndarray, rng: np.random.Generator,
                    sr: int = config.SR, target_floor: float | None = None) -> np.ndarray:
    """Add a PD donor's background noise (both signals are at -23 LUFS) and renormalise.

    The donor noise gain is set by bisection so that the result's noise floor equals
    `target_floor` (the donor's own floor), compensating for the recipient's own noise.
    """
    n = _tile(noise, len(y), rng)
    if target_floor is None:
        return normalize_loudness(y + n, sr)
    if floor_db(y, sr) >= target_floor:  # already as noisy as the donor
        return normalize_loudness(y, sr)
    lo, hi = 0.0, 2.0
    for _ in range(12):
        g = (lo + hi) / 2
        if floor_db(normalize_loudness(y + g * n, sr), sr) < target_floor:
            lo = g
        else:
            hi = g
    return normalize_loudness(y + (lo + hi) / 2 * n, sr)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = np.fft.rfft(white) / np.sqrt(f)
    p = np.fft.irfft(spec, n)
    return (p / (np.std(p) + 1e-12)).astype(np.float32)


def add_noise_snr(y: np.ndarray, snr_db: float, rng: np.random.Generator,
                  sr: int = config.SR) -> np.ndarray:
    """Add pink noise at `snr_db` relative to speech-active power, then renormalise."""
    db = _frame_db(y, sr)
    p_speech = np.mean(10 ** (db[db >= np.median(db)] / 10))
    n = pink_noise(len(y), rng) * np.sqrt(p_speech / 10 ** (snr_db / 10))
    return normalize_loudness(y + n, sr)


# ------------------------------------------------------------------ audits
def confound_audit(part_df: pd.DataFrame, features, nf_col="noise_floor_db",
                   thr=config.CONFOUND_R_THRESHOLD) -> pd.DataFrame:
    """Within-class Pearson r of each feature with the noise floor."""
    rows = []
    for f in features:
        r = {}
        for lab, name in ((0, "healthy"), (1, "pd")):
            sub = part_df[part_df.y == lab][[f, nf_col]].dropna()
            if len(sub) >= 4 and sub[f].std() > 0:
                rr, pp = stats.pearsonr(sub[f], sub[nf_col])
            else:
                rr, pp = np.nan, np.nan
            r[f"r_{name}"], r[f"p_{name}"] = rr, pp
        flagged = bool(np.nanmax(np.abs([r["r_healthy"], r["r_pd"]])) > thr)
        rows.append({"feature": f, **r, "flagged": flagged})
    return pd.DataFrame(rows)


def noise_sensitivity(clean: pd.DataFrame, noisy: pd.DataFrame, features) -> pd.Series:
    """Paired shift (clean -> noise-matched) of healthy participants, in pooled-SD units."""
    out = {}
    for f in features:
        d = noisy[f].values - clean[f].values
        sd = np.nanstd(np.concatenate([clean[f].values, noisy[f].values])) + 1e-12
        out[f] = float(np.nanmean(d) / sd)
    return pd.Series(out, name="shift_sd")
