"""Window-level feature bank for every processing condition (computed once, cached).

Conditions (column `cond`):
  orig         trimmed, central 6 s crop, -23 LUFS; 3 windows of 3 s; every speaker, k=0
  orig_aug     orig + pink noise at random SNR (15-35 dB), k=1,2; every speaker
  matched      Hindi HC + background noise of Hindi PD donor `donor` (noise floor matched), k=0
  matched_aug  matched + pink noise at random SNR, k=1,2
  full         NO mitigation: trimmed + normalised, all 3 s windows over the whole file

Which rows go into training/test for a fold is decided at training time, so noise donors can be
restricted to the fold's training speakers (no leakage). English speakers are never noise-matched:
their PD and HC recordings already have the same noise floor.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config
from .audio_io import load_audio
from .confounds import add_donor_noise, add_noise_snr, extract_noise, floor_db
from .features import extract_window_features, nuisance_features
from .preprocess import all_windows, make_windows, normalize_loudness, preprocess, trim_silence
from .qc import run_qc

BANK_PATH = config.CACHE_DIR / "feature_bank.csv"
SPEAKER_PATH = config.CACHE_DIR / "speakers.csv"


def _rng(*keys) -> np.random.Generator:
    h = hashlib.sha256(("|".join(map(str, (config.SEED, *keys)))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def aug_snr(pid: str, k: int) -> float:
    lo, hi = config.AUG_SNR_RANGE
    return float(_rng("snr", pid, k).uniform(lo, hi))


def _windows_feats(sig, meta):
    return [{**meta, "win": w_i, **extract_window_features(w)} for w_i, w in enumerate(make_windows(sig))]


def _job(kind, pid, raw, sig, extra):
    if kind == "orig":
        return _windows_feats(sig, {"pid": pid, "cond": "orig", "donor": "", "k": 0})
    if kind == "orig_aug":
        k = extra
        s = add_noise_snr(sig, aug_snr(pid, k), _rng("aug", pid, k))
        return _windows_feats(s, {"pid": pid, "cond": "orig_aug", "donor": "", "k": k})
    if kind == "matched":
        donor, noise, target = extra
        base = add_donor_noise(sig, noise, _rng("donor", pid, donor), target_floor=target)
        out = _windows_feats(base, {"pid": pid, "cond": "matched", "donor": donor, "k": 0})
        for k in range(1, config.N_VERSIONS):
            s = add_noise_snr(base, aug_snr(pid, k), _rng("aug", pid, donor, k))
            out += _windows_feats(s, {"pid": pid, "cond": "matched_aug", "donor": donor, "k": k})
        return out
    if kind == "full":
        s = normalize_loudness(trim_silence(raw))
        return [{"pid": pid, "cond": "full", "donor": "", "k": 0, "win": w_i, **extract_window_features(w)}
                for w_i, w in enumerate(all_windows(s))]
    raise ValueError(kind)


def _speaker_row(r, y_raw, y_proc):
    q = run_qc(y_raw)
    return {"pid": r.speaker_id, "language": r.language, "y": r.y, "file": r.file,
            "qc_status": q["status"], "qc_reasons": " ".join(q["reasons"]),
            **{f"qc_{k}": v for k, v in q["metrics"].items()},
            **{f"raw_{k}": v for k, v in nuisance_features(y_raw).items()},
            **{f"proc_{k}": v for k, v in nuisance_features(y_proc).items()},
            "proc_floor_db": floor_db(y_proc)}


def build_bank(meta: pd.DataFrame, n_jobs: int = -1, cache: bool = True, log=print):
    """Returns (window-level bank, speaker-level table with QC and recording-condition variables)."""
    if cache and BANK_PATH.exists() and SPEAKER_PATH.exists():
        log("Feature bank loaded from cache")
        return pd.read_csv(BANK_PATH).fillna({"donor": ""}), pd.read_csv(SPEAKER_PATH)
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    raw = {r.speaker_id: load_audio(r.path) for r in meta.itertuples()}
    proc = {pid: preprocess(y) for pid, y in raw.items()}
    speakers = pd.DataFrame([_speaker_row(r, raw[r.speaker_id], proc[r.speaker_id]) for r in meta.itertuples()])

    jobs = []
    for pid in meta.speaker_id:
        jobs.append(("orig", pid, None, proc[pid], None))
        jobs.append(("full", pid, raw[pid], None, None))
        for k in range(1, config.N_VERSIONS):
            jobs.append(("orig_aug", pid, None, proc[pid], k))
    for lang in config.NOISE_MATCH_LANGUAGES:
        sub = meta[meta.language == lang]
        donors = sub.speaker_id[sub.y == 1].tolist()
        noises = {d: extract_noise(proc[d]) for d in donors}
        floors = {d: floor_db(proc[d]) for d in donors}
        for h in sub.speaker_id[sub.y == 0]:
            for d in donors:
                jobs.append(("matched", h, None, proc[h], (d, noises[d], floors[d])))
    log(f"Extracting features: {len(jobs)} jobs")
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_job)(*j) for j in jobs)
    bank = pd.DataFrame([r for rows in res for r in rows])
    bank = bank.merge(meta[["speaker_id", "language", "y"]].rename(columns={"speaker_id": "pid"}), on="pid")
    if cache:
        bank.to_csv(BANK_PATH, index=False)
        speakers.to_csv(SPEAKER_PATH, index=False)
    return bank, speakers
