"""Interpretable acoustic features per 3 s window (parselmouth + librosa + numpy CPPS)."""
from __future__ import annotations

import warnings

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call

from . import config


# ---------------------------------------------------------------- helpers
def _runs(mask: np.ndarray):
    """Yield (start, length) of True runs."""
    if len(mask) == 0:
        return []
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return list(zip(starts, ends - starts))


def _pitch(snd: parselmouth.Sound):
    """Two-pass pitch (Hirst-style speaker-adaptive range) -> robust for both sexes."""
    p1 = snd.to_pitch(time_step=0.01, pitch_floor=config.PITCH_FLOOR, pitch_ceiling=config.PITCH_CEILING)
    f1 = p1.selected_array["frequency"]
    v = f1[f1 > 0]
    if len(v) >= 10:
        floor = max(config.PITCH_FLOOR, 0.75 * np.percentile(v, 25))
        ceil = min(config.PITCH_CEILING, 1.5 * np.percentile(v, 75))
        if ceil > floor + 20:
            p2 = snd.to_pitch(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceil)
            return p2, floor, ceil
    return p1, config.PITCH_FLOOR, config.PITCH_CEILING


def cpps(y: np.ndarray, sr: int, voiced_times: np.ndarray | None = None) -> float:
    """Smoothed cepstral peak prominence (Hillenbrand-style), vectorised numpy.

    40 ms Hann frames, 10 ms hop; cepstrum of the dB power spectrum; smoothed over
    7 frames in time and 5 bins in quefrency; peak searched in 60–330 Hz; prominence
    above a linear regression fitted over 1 ms–max quefrency. Averaged over voiced
    frames (falls back to all frames).
    """
    n, hop, nfft = int(0.04 * sr), int(0.01 * sr), 1024
    if len(y) < n + hop:
        return np.nan
    idx = np.arange(0, len(y) - n + 1, hop)
    frames = np.stack([y[i:i + n] for i in idx]) * np.hanning(n)
    spec = np.abs(np.fft.rfft(frames, nfft)) ** 2
    logspec = 10 * np.log10(spec + 1e-12)
    ceps = np.fft.irfft(logspec, nfft)[:, : nfft // 2]
    cdb = 10 * np.log10(ceps ** 2 + 1e-12)
    # smoothing (time then quefrency)
    k_t, k_q = 7, 5
    pad = np.pad(cdb, ((k_t // 2, k_t // 2), (0, 0)), mode="edge")
    cdb = np.stack([pad[i:i + k_t].mean(axis=0) for i in range(cdb.shape[0])])
    cdb = np.apply_along_axis(lambda r: np.convolve(r, np.ones(k_q) / k_q, mode="same"), 1, cdb)
    q = np.arange(nfft // 2) / sr
    lo, hi = int(np.ceil(sr / 330)), int(np.floor(sr / 60))
    fit = slice(int(0.001 * sr), nfft // 2)
    A = np.vstack([q[fit], np.ones(len(q[fit]))]).T
    coef, *_ = np.linalg.lstsq(A, cdb[:, fit].T, rcond=None)  # (2, n_frames)
    pk = lo + np.argmax(cdb[:, lo:hi], axis=1)
    peak_val = cdb[np.arange(len(pk)), pk]
    line = coef[0] * q[pk] + coef[1]
    cpp = peak_val - line
    if voiced_times is not None and len(voiced_times):
        centers = (idx + n / 2) / sr
        sel = np.min(np.abs(centers[:, None] - voiced_times[None, :]), axis=1) < 0.006
        if sel.sum() >= 5:
            return float(np.mean(cpp[sel]))
    return float(np.mean(cpp))


def nuisance_features(y: np.ndarray, sr: int = config.SR) -> dict:
    """Recording-condition variables (NOT used by the speech model)."""
    snd = parselmouth.Sound(y.astype(np.float64), sr)
    it = snd.to_intensity(minimum_pitch=75.0).values.flatten()
    it = it[np.isfinite(it)]
    return {"duration": len(y) / sr,
            "noise_floor_db": float(np.percentile(it, 5)) if len(it) else np.nan,
            "mean_loudness": float(np.mean(it)) if len(it) else np.nan}


# ---------------------------------------------------------------- main
def extract_window_features(y: np.ndarray, sr: int = config.SR, mfcc: bool = True,
                            denoise_mfcc: bool = True) -> dict:
    y = np.asarray(y, dtype=np.float32)
    out = {k: np.nan for k in config.ACOUSTIC_FEATURES}
    snd = parselmouth.Sound(y.astype(np.float64), sr)
    dur = len(y) / sr

    pitch, floor, ceil = _pitch(snd)
    f0 = pitch.selected_array["frequency"]
    t = pitch.xs()
    voiced = f0 > 0
    if voiced.sum() >= 5:
        fv = f0[voiced]
        med = np.median(fv)
        st = 12 * np.log2(fv / med)
        out["f0_median_hz"] = float(med)
        out["f0_sd_st"] = float(np.std(st))
        out["f0_range_st"] = float(np.percentile(st, 95) - np.percentile(st, 5))

    # perturbation measures (voiced periods only, via cross-correlation point process)
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", floor, ceil)
        out["jitter_local"] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["jitter_rap"] = call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer_local"] = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        out["jitter_ppq5"] = call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer_apq3"] = call([snd, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        out["shimmer_apq5"] = call([snd, pp], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        out["shimmer_apq11"] = call([snd, pp], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except Exception:
        pass

    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=floor, silence_threshold=0.1, periods_per_window=1.0)
    hv = harm.values.flatten()
    hv = hv[hv > -200]
    if len(hv):
        out["hnr"] = float(np.mean(hv))

    out["cpps"] = cpps(y, sr, voiced_times=t[voiced])

    # timing / prosody from the voicing track (no absolute energy thresholds)
    step = 0.01
    pauses = [l for s, l in _runs(~voiced) if l * step >= 0.15]
    out["pause_ratio"] = float(sum(pauses) * step / dur)
    vsegs = [l for s, l in _runs(voiced) if l * step >= 0.05]
    out["voiced_seg_rate"] = float(len(vsegs) / dur)
    inten = snd.to_intensity(minimum_pitch=75.0)
    iv = np.array([inten.get_value(tt) for tt in t[voiced]], dtype=float)
    iv = iv[np.isfinite(iv)]
    if len(iv) >= 5:
        out["intensity_sd"] = float(np.std(iv))

    for k, v in list(out.items()):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            out[k] = np.nan

    if mfcc:
        ym = y
        if denoise_mfcc:  # spectral denoising ONLY on the MFCC path, same for both classes
            import noisereduce as nr
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ym = nr.reduce_noise(y=y, sr=sr, stationary=True).astype(np.float32)
        M = librosa.feature.mfcc(y=ym, sr=sr, n_mfcc=14, n_fft=512, hop_length=160)[1:]
        for i in range(13):
            out[f"mfcc{i + 1}_mean"] = float(M[i].mean())
            out[f"mfcc{i + 1}_sd"] = float(M[i].std())
    out.update(nuisance_features(y, sr))
    return out
