"""Per-recording quality checks (used for training data and by the app)."""
from __future__ import annotations

import numpy as np
import parselmouth

from . import config


def _frame_db(y: np.ndarray, sr: int, frame=0.025, hop=0.010) -> np.ndarray:
    n, h = int(frame * sr), int(hop * sr)
    if len(y) < n:
        return np.array([10 * np.log10(np.mean(y ** 2) + 1e-12)])
    idx = np.arange(0, len(y) - n + 1, h)
    frames = np.stack([y[i:i + n] for i in idx])
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def voiced_fraction(y: np.ndarray, sr: int) -> float:
    if len(y) < int(0.1 * sr) or np.max(np.abs(y)) < 1e-6:
        return 0.0
    snd = parselmouth.Sound(y.astype(np.float64), sr)
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=config.PITCH_FLOOR,
                      pitch_ceiling=config.PITCH_CEILING).selected_array["frequency"]
    return float(np.mean(f0 > 0)) if len(f0) else 0.0


def estimate_snr(y: np.ndarray, sr: int) -> float:
    """Speech-active (90th pct frame energy) vs. silent-frame (10th pct) energy, in dB."""
    db = _frame_db(y, sr)
    return float(np.percentile(db, 90) - np.percentile(db, 10))


def run_qc(y: np.ndarray, sr: int = config.SR) -> dict:
    reasons, status = [], "pass"

    def bump(level, msg):
        nonlocal status
        reasons.append(msg)
        order = {"pass": 0, "warn": 1, "fail": 2}
        if order[level] > order[status]:
            status = level

    duration = len(y) / sr
    rms_dbfs = float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)) if len(y) else -120.0
    clip_ratio = float(np.mean(np.abs(y) >= 0.999)) if len(y) else 0.0
    silent = rms_dbfs < config.QC_SILENCE_DBFS
    snr = estimate_snr(y, sr) if (len(y) and not silent) else 0.0
    vf = voiced_fraction(y, sr) if not silent else 0.0

    if duration < config.QC_MIN_DURATION:
        bump("fail", f"Recording is too short ({duration:.1f} s); at least "
                     f"{config.QC_MIN_DURATION:.0f} s of speech is needed (6–10 s recommended).")
    elif duration < 2 * config.WIN_SECONDS:
        bump("warn", f"Recording is short ({duration:.1f} s); 6–10 s gives a more reliable result.")
    if silent:
        bump("fail", f"Recording is silent or nearly silent (level {rms_dbfs:.0f} dBFS).")
    if clip_ratio > config.QC_CLIP_FAIL:
        bump("fail", f"Heavy clipping/distortion ({clip_ratio * 100:.1f}% of samples). "
                     "Move the phone a little further away or speak less loudly.")
    elif clip_ratio > config.QC_CLIP_WARN:
        bump("warn", f"Some clipping detected ({clip_ratio * 100:.2f}% of samples).")
    if not silent:
        if vf < config.QC_VOICED_FAIL:
            bump("fail", f"Too little voiced speech detected ({vf * 100:.0f}% of frames).")
        elif vf < config.QC_VOICED_WARN:
            bump("warn", f"Little voiced speech detected ({vf * 100:.0f}% of frames).")
        if snr < config.QC_SNR_FAIL:
            bump("fail", f"Background noise is too high (estimated SNR {snr:.0f} dB).")
        elif snr < config.QC_SNR_WARN:
            bump("warn", f"Noticeable background noise (estimated SNR {snr:.0f} dB).")
    if not reasons:
        reasons.append("All quality checks passed.")
    return {"status": status, "reasons": reasons,
            "metrics": {"duration_s": round(duration, 2), "rms_dbfs": round(rms_dbfs, 1),
                        "clip_ratio": round(clip_ratio, 5), "snr_db": round(snr, 1),
                        "voiced_fraction": round(vf, 3)}}
