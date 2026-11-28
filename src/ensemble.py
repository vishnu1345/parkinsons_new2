"""Soft-voting ensembles of the five base models (fixed before running them).

* ``ens_all``  — average of the calibrated P(PD) of all five models (LR, SVM, RF, kNN, NB).
* ``ens_top2`` — average of the two models with the best inner-CV balanced accuracy. The ranking
  uses only the training speakers of the current fold (the same grouped inner splits used for
  tuning), so the held-out speaker never influences which two models are picked. The pair can
  differ between folds.

Each member is tuned and calibrated exactly as when it is used on its own (``train.fit_model``).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score

from . import config

ENSEMBLES = ("ens_top2", "ens_all")
MEMBERS = ("lr", "svm", "rf", "knn", "nb")
SIMPLICITY = ("nb", "lr", "knn", "svm", "rf")   # tie-break when two members score the same


class SoftVote:
    """Averages P(PD) of already-fitted calibrated members. Picklable (used in saved bundles)."""

    def __init__(self, members, names, inner_ba=None):
        self.members, self.names = list(members), list(names)
        self.inner_ba = dict(inner_ba or {})
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.members], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= config.DECISION_THRESHOLD).astype(int)


def inner_balanced_accuracy(pipe, X, y, groups, splits, weights):
    """Balanced accuracy of a tuned (uncalibrated) pipeline on the inner validation splits.

    Predictions from all inner folds are pooled; speaker-balanced weights stop speakers with more
    windows from counting more.
    """
    yhat = np.full(len(y), -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in splits:
            yhat[va] = clone(pipe).fit(X[tr], y[tr]).predict(X[va])
    m = yhat >= 0
    return float(balanced_accuracy_score(y[m], yhat[m], sample_weight=weights[m]))


def fit_ensemble(kind, X, y, groups, n_main, n_mfcc, seed=config.SEED, tune=True, **kw):
    from .train import balanced_weights, fit_model   # local import: train imports this module

    if kind not in ENSEMBLES:
        raise ValueError(kind)
    y, groups = np.asarray(y), np.asarray(groups)
    fitted, scores = {}, {}
    for m in MEMBERS:
        cal, best, splits = fit_model(X, y, groups, n_main, n_mfcc, m, seed=seed, tune=tune,
                                      return_tuned=True, **kw)
        fitted[m] = cal
        if kind == "ens_top2":
            scores[m] = inner_balanced_accuracy(best, X, y, groups, splits, balanced_weights(y, groups))
    if kind == "ens_all":
        names = list(MEMBERS)
    else:
        names = sorted(MEMBERS, key=lambda m: (-scores[m], SIMPLICITY.index(m)))[:2]
    return SoftVote([fitted[m] for m in names], names, scores)
