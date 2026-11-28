"""End-to-end inference for the app: QC -> features -> speech / fused model -> Yes/No -> PDF.

Which score decides the result:
  recording + questionnaire -> fused model (the chosen one, see models/model_card.json), P(PD) >= 0.5
  recording only            -> speech-only model, P(PD) >= 0.5
  questionnaire only        -> fixed rule, total/40 >= 0.25 (no model)
The person's language (Hindi / English) selects the per-language z-scoring the models were trained with.
"""
from __future__ import annotations

import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import parselmouth

from . import config
from . import questionnaire as qmod
from .audio_io import load_audio
from .features import extract_window_features
from .preprocess import make_windows, preprocess
from .qc import run_qc

COLORS = {"No": "#2e7d32", "Yes": "#c62828"}


def load_models() -> dict:
    out = {}
    for key, path in (("speech", config.SPEECH_MODEL_PATH), ("fused", config.FUSED_MODEL_PATH)):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found. Run `python scripts/train_all.py` first.")
        out[key] = joblib.load(path)
    return out


def load_card() -> dict | None:
    try:
        return json.loads(config.MODEL_CARD_PATH.read_text())
    except Exception:  # noqa: BLE001
        return None


@lru_cache(maxsize=1)
def _speaker_table() -> pd.DataFrame | None:
    p = config.FEATURES_DIR / "speaker_features.csv"
    return pd.read_csv(p) if p.exists() else None


def healthy_range(feature: str, language: str, bundle: dict) -> tuple[float, float] | None:
    """10th-90th percentile of healthy training speakers of the same language (clean audio)."""
    ref = bundle.get("healthy_ref", {}).get(language, {})
    if feature in ref:
        return ref[feature]
    t = _speaker_table()
    if t is None or feature not in t:
        return None
    v = t[(t.language == language) & (t.y == 0)][feature].dropna()
    return (float(v.quantile(.1)), float(v.quantile(.9))) if len(v) else None


def describe_features(values: dict, language: str, bundle: dict) -> list[dict]:
    out = []
    for f in bundle["main"][:len(config.VOICE_QUALITY_FEATURES)] + config.INFO_ONLY_FEATURES:
        v, r = values.get(f, np.nan), healthy_range(f, language, bundle)
        if r is None or v is None or not np.isfinite(v):
            continue
        label, unit = config.FEATURE_INFO.get(f, (f, ""))
        pos = "lower than" if v < r[0] else "higher than" if v > r[1] else "within"
        out.append({"feature": f, "label": label, "value": float(v), "p10": r[0], "p90": r[1],
                    "position": pos, "used_by_model": f not in config.INFO_ONLY_FEATURES,
                    "text": f"{label} is {pos} the typical healthy range "
                            f"({r[0]:.3g}–{r[1]:.3g}{(' ' + unit) if unit else ''}; yours {v:.3g})."})
    return out


def _predict(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    cols = bundle["main"] + bundle["mfcc"]
    z = bundle["norm"].transform(frame)
    return bundle["calibrated"].predict_proba(z[cols].to_numpy(float))[:, 1]


def analyze_audio(path, language: str, models: dict) -> dict:
    y = load_audio(path)
    qc = run_qc(y)
    res = {"qc": qc, "waveform": y[:: max(1, len(y) // 4000)], "duration": len(y) / config.SR,
           "p_speech": None}
    if qc["status"] == "fail":
        return res
    yp = preprocess(y)
    wins = make_windows(yp)
    frame = pd.DataFrame([extract_window_features(w) for w in wins])
    frame["language"] = language
    p_win = _predict(models["speech"], frame)
    mean_feats = frame.drop(columns="language").mean(numeric_only=True).to_dict()
    snd = parselmouth.Sound(yp.astype(np.float64), config.SR)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=config.PITCH_FLOOR, pitch_ceiling=config.PITCH_CEILING)
    f0 = pitch.selected_array["frequency"]
    res.update({"p_speech": float(np.mean(p_win)), "p_windows": p_win.tolist(), "n_windows": len(wins),
                "frame": frame, "features": mean_feats, "pitch_t": pitch.xs().tolist(),
                "pitch_f0": np.where(f0 > 0, f0, np.nan).tolist(),
                "feature_summary": describe_features(mean_feats, language, models["speech"])})
    return res


def fused_probability(speech: dict, q: dict, models: dict) -> float:
    frame = speech["frame"].copy()
    for name, col in zip(("non_motor", "motor_autonomic", "voice"), config.QUESTIONNAIRE_FEATURES):
        frame[col] = q["subscores"][name]["score"]
    return float(np.mean(_predict(models["fused"], frame)))


def model_label(bundle) -> str:
    """Plain-language name of a saved model bundle (e.g. 'logistic regression')."""
    return config.PLAIN_NAMES.get((bundle or {}).get("model"), "logistic regression")


def decide(p_speech, p_fused, q, names: dict | None = None) -> dict:
    names = names or {}
    if p_fused is not None:
        s, t, used, how = p_fused, config.DECISION_THRESHOLD, "speech + questionnaire", \
            f"fused model ({names.get('fused', 'logistic regression')} on voice features + questionnaire sub-scores)"
    elif p_speech is not None:
        s, t, used, how = p_speech, config.DECISION_THRESHOLD, "speech only (questionnaire skipped)", \
            f"speech-only model ({names.get('speech', 'logistic regression')} on voice features)"
    elif q is not None:
        s, t, used, how = q["Q"], config.Q_ONLY_THRESHOLD, "questionnaire only (speech analysis unavailable)", \
            "questionnaire rule (total / 40)"
    else:
        raise ValueError("Neither a usable recording nor a questionnaire was provided.")
    band = "Yes" if s >= t else "No"
    return {"score": float(s), "band": band, "threshold": t, "inputs_used": used, "method": how,
            "recommendation": config.RECOMMENDATIONS[band], "color": COLORS[band]}


def run_screening(audio_path=None, answers: dict | None = None, language: str = "hindi",
                  models: dict | None = None, participant_id: str = "", make_pdf: bool = True) -> dict:
    if language not in config.LANGUAGES:
        raise ValueError(f"language must be one of {config.LANGUAGES}")
    models = models or load_models()
    speech = analyze_audio(audio_path, language, models) if audio_path is not None else None
    q = qmod.score(answers) if answers is not None else None
    p = speech["p_speech"] if speech else None
    notes = []
    if speech is None:
        notes.append("No recording provided: speech analysis not performed.")
    elif p is None:
        notes.append("The recording failed the quality checks, so speech analysis was not performed.")
    if q is None:
        notes.append("Questionnaire skipped: result is based on speech only. The speech-only model "
                     "was not better than chance in testing, so treat this result with caution.")
    p_fused = fused_probability(speech, q, models) if (p is not None and q is not None) else None
    decision = decide(p, p_fused, q, {k: model_label(v) for k, v in models.items()})
    if speech is not None:
        speech.pop("frame", None)
    result = {"date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "participant_id": participant_id,
              "language": language, "speech": speech, "questionnaire": q, "p_fused": p_fused,
              "decision": decision, "notes": notes, "disclaimer": config.DISCLAIMER}
    if make_pdf:
        from .report import build_pdf
        result["pdf"] = build_pdf(result)
    return result
