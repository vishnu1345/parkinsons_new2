"""Leakage-safe speaker-level evaluation for the fused dataset.

Main scheme: leave-one-Hindi-speaker-out (LOHO). In each of the 22 folds one Hindi speaker is the
test set; every other speaker (21 Hindi + all 22 English) is training data. Everything learned from
data (per-language z-scoring, imputation, scaling, PCA, tuning, calibration, noise donors) is fitted
on the training speakers of that fold only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config
from .bank import _rng
from .normalize import LanguageZScore
from .train import fit_model

MODES = ("mitigated", "mitigated_cleantest", "crop_only", "none", "raw")


class Data:
    """Window bank + speaker table (+ questionnaire sub-scores) with fast fold assembly."""

    def __init__(self, bank: pd.DataFrame, speakers: pd.DataFrame, questionnaire: pd.DataFrame | None = None):
        self.df = bank.reset_index(drop=True).copy()
        self.df["donor"] = self.df["donor"].fillna("").astype(str)
        sp = speakers.set_index("pid")
        self.pids = speakers.pid.tolist()
        self.status = dict(zip(speakers.pid, speakers.y.astype(int)))   # TRUE labels (drive processing)
        self.lang = dict(zip(speakers.pid, speakers.language))
        self.hindi = [p for p in self.pids if self.lang[p] == "hindi"]
        self.english = [p for p in self.pids if self.lang[p] == "english"]
        self.raw = pd.DataFrame({"pid": self.pids, "language": [self.lang[p] for p in self.pids],
                                 "duration": sp.loc[self.pids, "raw_duration"].to_numpy(),
                                 "noise_floor_db": sp.loc[self.pids, "raw_noise_floor_db"].to_numpy(),
                                 "mean_loudness": sp.loc[self.pids, "raw_mean_loudness"].to_numpy()})
        if questionnaire is not None:
            q = questionnaire.set_index("speaker_id")
            subs = pd.DataFrame({
                "q_non_motor": q[config.QUESTION_ITEMS[0:3]].sum(axis=1),
                "q_motor_autonomic": q[config.QUESTION_ITEMS[3:6]].sum(axis=1),
                "q_voice": q[config.QUESTION_ITEMS[6:10]].sum(axis=1),
                "q_total": q["questionnaire_total"]})
            self.q = subs.loc[self.pids]
            self.df = self.df.join(subs, on="pid")
            self.raw = self.raw.join(subs, on="pid")
        else:
            self.q = None
        self.index = {key: np.asarray(g) for key, g in self.df.groupby(["pid", "cond", "donor", "k"]).groups.items()}

    def rows(self, pid, cond, donor="", k=0):
        return self.index.get((pid, cond, donor, k), np.array([], int))

    def _needs_matching(self, p):
        return self.status[p] == 0 and self.lang[p] in config.NOISE_MATCH_LANGUAGES

    def fold_rows(self, train, test, mode, fold_key):
        """Row indices for one fold. Processing is decided by TRUE status (fixed under permutation)."""
        tr, te = [], []
        if mode in ("mitigated", "mitigated_cleantest"):
            donors_pool = {lang: [p for p in train if self.status[p] == 1 and self.lang[p] == lang]
                           for lang in config.NOISE_MATCH_LANGUAGES}
            for p in train:
                if self._needs_matching(p):
                    pool = donors_pool[self.lang[p]]
                    donors = _rng("donors", fold_key, p).choice(pool, size=config.N_VERSIONS,
                                                                replace=len(pool) < config.N_VERSIONS)
                    for k, d in enumerate(donors):
                        tr.append(self.rows(p, "matched" if k == 0 else "matched_aug", d, k))
                else:
                    for k in range(config.N_VERSIONS):
                        tr.append(self.rows(p, "orig" if k == 0 else "orig_aug", "", k))
            for p in test:
                if self._needs_matching(p) and mode == "mitigated":
                    te.extend(self.rows(p, "matched", d, 0) for d in donors_pool[self.lang[p]])
                else:
                    te.append(self.rows(p, "orig"))
        elif mode == "crop_only":
            tr = [self.rows(p, "orig") for p in train]
            te = [self.rows(p, "orig") for p in test]
        elif mode == "none":
            tr = [self.rows(p, "full") for p in train]
            te = [self.rows(p, "full") for p in test]
        else:
            raise ValueError(mode)
        cat = lambda parts: np.concatenate(parts) if len(parts) else np.array([], int)
        return cat(tr), cat(te)


def _xy(frame: pd.DataFrame, cols):
    return frame[list(cols)].to_numpy(float)


def cv_predict(data: Data, main, mfcc, model, splits, mode, labels=None, fold_tag="loho",
               tune=True, return_folds=False, q_fn=None, **fit_kw):
    """Out-of-fold speaker probabilities (mean over the test speaker's windows / donor versions).

    q_fn(train_pids) -> DataFrame (index pid) optionally replaces questionnaire columns per fold
    (used to regenerate synthetic answers from the training fold only).
    """
    labels = labels if labels is not None else data.status
    main, mfcc = list(main), list(mfcc)
    cols = main + mfcc
    prob, folds = {}, []
    for f_i, (train, test) in enumerate(splits):
        if mode == "raw":
            R = data.raw.set_index("pid")
            ftr, fte = R.loc[train].reset_index(), R.loc[test].reset_index()
        else:
            itr, ite = data.fold_rows(train, test, mode, f"{fold_tag}-{f_i}")
            ftr, fte = data.df.loc[itr], data.df.loc[ite]
        if q_fn is not None:
            qs = q_fn(train)
            ftr, fte = ftr.copy(), fte.copy()
            for c in qs.columns:
                if c in cols:
                    ftr[c], fte[c] = ftr.pid.map(qs[c]), fte.pid.map(qs[c])
        norm = LanguageZScore(cols).fit(ftr)                         # training rows only
        ftr, fte = norm.transform(ftr), norm.transform(fte)
        gtr, gte = ftr.pid.to_numpy(), fte.pid.to_numpy()
        ytr = np.array([labels[p] for p in gtr])
        m = fit_model(_xy(ftr, cols), ytr, gtr, len(main), len(mfcc), model, tune=tune, **fit_kw)
        p_win = m.predict_proba(_xy(fte, cols))[:, 1]
        for p in test:
            prob[p] = float(np.mean(p_win[gte == p]))
        if return_folds:
            folds.append({"train_pids": set(gtr), "test_pids": set(gte), "model": m, "norm": norm,
                          "train_X": _xy(ftr, cols), "test_X": _xy(fte, cols)})
    order = [p for p in data.pids if p in prob]
    out = pd.Series(prob).loc[order]
    return (out, folds) if return_folds else out


def loho_splits(data: Data, with_english: bool = True):
    """Leave one Hindi speaker out; English speakers are always in training (unless with_english=False)."""
    rest = data.english if with_english else []
    return [([q for q in data.hindi if q != p] + rest, [p]) for p in data.hindi]


def kfold_splits(data: Data, seed, k=5):
    """Stratified k-fold over Hindi speakers; English always in training."""
    h = np.array(data.hindi)
    y = np.array([data.status[p] for p in h])
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(h[a].tolist() + data.english, h[b].tolist()) for a, b in skf.split(h, y)]


# ------------------------------------------------------------- metrics
def metrics(y, p, thr=config.DECISION_THRESHOLD) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"balanced_accuracy": balanced_accuracy_score(y, yhat),
            "auc": roc_auc_score(y, p) if len(set(y)) == 2 else np.nan,
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "f1": f1_score(y, yhat, zero_division=0),
            "tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp)}


def bootstrap_ci(y, p, n=config.N_BOOT, seed=config.SEED, thr=config.DECISION_THRESHOLD):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    ba, auc = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        ba.append(balanced_accuracy_score(y[i], (p[i] >= thr).astype(int)))
        auc.append(roc_auc_score(y[i], p[i]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {"ba_ci": q(ba), "auc_ci": q(auc)}


def permuted_labels(data: Data, seed) -> dict:
    """Labels shuffled across speakers WITHIN each language (keeps the 13:9 balance per language)."""
    rng = np.random.default_rng(seed)
    out = {}
    for grp in (data.hindi, data.english):
        ys = np.array([data.status[p] for p in grp])
        out.update(dict(zip(grp, rng.permutation(ys))))
    return out


def _perm_once(data, main, mfcc, model, mode, seed, tune, with_english):
    perm = permuted_labels(data, seed)
    probs = cv_predict(data, main, mfcc, model, loho_splits(data, with_english), mode, labels=perm,
                       fold_tag=f"perm{seed}", tune=tune)
    yp = np.array([perm[p] for p in probs.index])
    return (balanced_accuracy_score(yp, (probs.values >= config.DECISION_THRESHOLD).astype(int)),
            roc_auc_score(yp, probs.values))


def permutation_test(data, main, mfcc, model, mode, observed_ba, n_perm=config.N_PERM, n_jobs=-1,
                     tune=True, with_english=True):
    """Full LOHO (tuning + calibration included) on shuffled labels; recording processing held fixed."""
    res = Parallel(n_jobs=n_jobs)(delayed(_perm_once)(data, main, mfcc, model, mode,
                                                     config.SEED * 1000 + i, tune, with_english)
                                  for i in range(n_perm))
    null_ba = np.array([r[0] for r in res])
    p = (1 + np.sum(null_ba >= observed_ba - 1e-12)) / (1 + n_perm)
    return float(p), null_ba


def repeated_kfold(data, main, mfcc, model, mode, n_rep=config.N_REPEATS_KFOLD, n_jobs=-1):
    def one(r):
        probs = cv_predict(data, main, mfcc, model, kfold_splits(data, config.SEED + r), mode, fold_tag=f"k5r{r}")
        y = np.array([data.status[p] for p in probs.index])
        return (balanced_accuracy_score(y, (probs.values >= config.DECISION_THRESHOLD).astype(int)),
                roc_auc_score(y, probs.values))
    res = Parallel(n_jobs=n_jobs)(delayed(one)(r) for r in range(n_rep))
    ba, auc = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    return {"k5_ba_mean": ba.mean(), "k5_ba_sd": ba.std(), "k5_auc_mean": auc.mean(), "k5_auc_sd": auc.std()}
