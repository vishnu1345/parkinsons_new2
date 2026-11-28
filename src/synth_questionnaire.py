"""Synthetic 10-item questionnaire answers for speakers without real answers (English MDVR-KCL).

How an answer is generated (all settings fixed a priori in config.py):
1. Marginals: for each item and class (PD / HC), the answer distribution (0-4) is the empirical
   distribution of the REAL Hindi answers of that class, smoothed with a Dirichlet prior
   (Q_DIRICHLET_PRIOR per level). So synthetic PD/HC answers are exactly as (in)distinct as real ones.
2. Correlation: each speaker gets a latent severity. English PD: from Hoehn & Yahr stage (global)
   and UPDRS speech items II-5 + III-18 (voice items). HC: random. Items follow the latent with
   correlation Q_LATENT_RHO (Gaussian copula), so more severe speakers tend to answer higher.
3. Answer = the quantile of the item's marginal at the latent value.

`hindi_ref` should contain only speakers allowed to inform the generator. In cross-validation, pass
the training fold's Hindi speakers only, so a held-out Hindi speaker never shapes the synthetic data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config

LEVELS = np.arange(5)


def marginals(hindi_ref: pd.DataFrame, prior: float = config.Q_DIRICHLET_PRIOR) -> dict:
    """{(y, item): cumulative probabilities over answers 0..4} from real answers."""
    out = {}
    for y in (0, 1):
        sub = hindi_ref[hindi_ref.y == y]
        if len(sub) < 3:
            raise ValueError(f"need >= 3 real reference speakers of class {y}, got {len(sub)}")
        for it in config.QUESTION_ITEMS:
            counts = sub[it].value_counts().reindex(LEVELS, fill_value=0).to_numpy(float) + prior
            out[(y, it)] = np.cumsum(counts / counts.sum())
    return out


def _z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def latents(target: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(global, voice) latent severity per speaker, roughly unit variance within each class."""
    n = len(target)
    g, v = np.zeros(n), np.zeros(n)
    y = target.y.to_numpy()
    hy = pd.to_numeric(target.get("hoehn_yahr"), errors="coerce").to_numpy(float) if "hoehn_yahr" in target else np.full(n, np.nan)
    sp = (pd.to_numeric(target.get("updrs_ii5"), errors="coerce").fillna(0).to_numpy(float)
          + pd.to_numeric(target.get("updrs_iii18"), errors="coerce").fillna(0).to_numpy(float)) \
        if "updrs_ii5" in target else np.zeros(n)
    for cls in (0, 1):
        m = y == cls
        e1, e2 = rng.standard_normal(m.sum()), rng.standard_normal(m.sum())
        if cls == 1 and np.isfinite(hy[m]).all() and m.sum() > 1:
            gg = 0.8 * _z(hy[m]) + 0.6 * e1
            vv = 0.5 * gg + 0.6 * _z(sp[m]) + 0.6 * e2
        else:  # healthy, or no clinical scores: random, global and voice moderately related
            gg = e1
            vv = 0.5 * e1 + np.sqrt(0.75) * e2
        g[m], v[m] = _z(gg), _z(vv)
    return g, v


def generate(target: pd.DataFrame, hindi_ref: pd.DataFrame, seed: int,
             rho: float = config.Q_LATENT_RHO) -> pd.DataFrame:
    """Synthetic answers for every row of `target` (needs columns speaker_id, y; optional clinical)."""
    rng = np.random.default_rng(seed)
    cdf = marginals(hindi_ref)
    g, v = latents(target, rng)
    out = pd.DataFrame({"speaker_id": target.speaker_id.to_numpy(), "y": target.y.to_numpy()})
    for it in config.QUESTION_ITEMS:
        lat = v if it in config.VOICE_ITEMS else g
        z = rho * lat + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(target))
        u = norm.cdf(z)
        out[it] = [int(np.searchsorted(cdf[(yy, it)], uu, side="left")) for yy, uu in zip(out.y, u)]
    out[config.QUESTION_ITEMS] = out[config.QUESTION_ITEMS].clip(0, 4)
    out["questionnaire_total"] = out[config.QUESTION_ITEMS].sum(axis=1)
    return out


def load_real_hindi(meta: pd.DataFrame) -> pd.DataFrame:
    """Real Hindi answers, keyed by the fused dataset's speaker_id (matched via the source file)."""
    src = pd.read_csv(config.QUESTIONNAIRE_SOURCE)
    src_map = dict(zip(src.audio_file, src.index))
    rows = []
    hi = meta[meta.language == "hindi"]
    missing = [s for s in hi.source_file if s not in src_map]
    if missing:
        raise ValueError(f"no real answers for Hindi source files: {missing}")
    for r in hi.itertuples():
        s = src.loc[src_map[r.source_file]]
        lab = 1 if s.label == "Parkinsons" else 0
        if lab != r.y:
            raise ValueError(f"{r.speaker_id}: questionnaire label {s.label} != audio label {r.label}")
        rows.append({"speaker_id": r.speaker_id, "y": r.y, **{it: int(s[it]) for it in config.QUESTION_ITEMS}})
    df = pd.DataFrame(rows)
    df["questionnaire_total"] = df[config.QUESTION_ITEMS].sum(axis=1)
    return df


def build(meta: pd.DataFrame, seed: int, all_synthetic: bool = False,
          hindi_ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full 44-speaker questionnaire table: real Hindi (unless all_synthetic) + synthetic English."""
    real = load_real_hindi(meta)
    ref = real if hindi_ref is None else hindi_ref
    parts = []
    if all_synthetic:
        syn_hi = generate(meta[meta.language == "hindi"], ref, seed + 100_000)
        parts.append(syn_hi.assign(data_type="synthetic"))
    else:
        parts.append(real.assign(data_type="real"))
    parts.append(generate(meta[meta.language == "english"], ref, seed).assign(data_type="synthetic"))
    q = pd.concat(parts, ignore_index=True)
    q = meta[["speaker_id", "language", "label"]].merge(q, on="speaker_id", validate="one_to_one")
    q["gen_seed"] = np.where(q.data_type == "synthetic", seed, -1)
    return q[["speaker_id", "language", "label", "y", *config.QUESTION_ITEMS, "questionnaire_total",
              "data_type", "gen_seed"]]
