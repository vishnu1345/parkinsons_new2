"""Load and validate fused_dataset/metadata.csv against the audio files (pathlib only)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import soundfile as sf

from . import config

REQUIRED = ["file", "speaker_id", "language", "label", "label_int", "source_file", "duration_s"]


class ValidationError(RuntimeError):
    pass


def load_metadata(path=config.METADATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["path"] = [config.DATA_ROOT / f for f in df["file"]]
    df["y"] = df["label_int"].astype(int)
    return df


def _pcm_hash(path) -> str:
    y, _ = sf.read(path, dtype="int16", always_2d=False)
    return hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()


def validate(df: pd.DataFrame) -> dict:
    """Check every assumption the pipeline makes. Raises ValidationError with ALL problems found."""
    errors, info = [], {}
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValidationError(f"metadata.csv is missing columns: {missing}")

    if df.speaker_id.duplicated().any():
        errors.append(f"duplicate speaker_id: {df.speaker_id[df.speaker_id.duplicated()].tolist()}")
    if df.file.duplicated().any():
        errors.append(f"duplicate file entries: {df.file[df.file.duplicated()].tolist()}")
    bad_lang = set(df.language) - set(config.LANGUAGES)
    if bad_lang:
        errors.append(f"unknown language values: {sorted(bad_lang)}")
    lab_map = {"PD": 1, "HC": 0}
    for r in df.itertuples():
        if r.label not in lab_map or lab_map[r.label] != r.label_int:
            errors.append(f"{r.file}: label '{r.label}' does not match label_int {r.label_int}")
        if not str(r.file).startswith(f"{r.label}/"):
            errors.append(f"{r.file}: file is not in the folder of its label ({r.label}/)")
        prefix = {"hindi": "hi_", "english": "en_"}.get(r.language, "?")
        if not r.path.name.startswith(prefix):
            errors.append(f"{r.file}: file name does not match language '{r.language}'")

    # files on disk vs metadata
    on_disk = {str(p.relative_to(config.DATA_ROOT)) for p in config.DATA_ROOT.glob("*/*.wav")}
    listed = set(df.file)
    if on_disk - listed:
        errors.append(f"audio files not in metadata.csv: {sorted(on_disk - listed)}")
    if listed - on_disk:
        errors.append(f"metadata rows without an audio file: {sorted(listed - on_disk)}")

    # format + duration + exact duplicate audio
    fmt, hashes = [], {}
    for r in df.itertuples():
        if not r.path.exists():
            continue
        i = sf.info(r.path)
        fmt.append((i.samplerate, i.channels, i.subtype))
        if (i.samplerate, i.channels, i.subtype) != (config.SR, 1, "PCM_16"):
            errors.append(f"{r.file}: expected 16 kHz mono PCM_16, got {i.samplerate} Hz, "
                          f"{i.channels} ch, {i.subtype}")
        if abs(i.duration - r.duration_s) > 0.05:
            errors.append(f"{r.file}: duration {i.duration:.2f} s differs from metadata {r.duration_s} s")
        h = _pcm_hash(r.path)
        if h in hashes:
            errors.append(f"{r.file}: identical audio to {hashes[h]}")
        hashes[h] = r.file

    counts = df.groupby(["language", "y"]).size().to_dict()
    for key, n in config.EXPECTED_COUNTS.items():
        if counts.get(key, 0) != n:
            errors.append(f"expected {n} speakers for {key} (language, label), found {counts.get(key, 0)}")

    if errors:
        raise ValidationError("Dataset validation failed:\n  - " + "\n  - ".join(errors))
    info["counts"] = {f"{k[0]}_{'PD' if k[1] else 'HC'}": int(v) for k, v in counts.items()}
    info["formats"] = sorted(set(fmt))
    info["n_speakers"] = len(df)
    return info
