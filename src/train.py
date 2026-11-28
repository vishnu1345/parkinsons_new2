"""Model construction and in-fold fitting (tuning + calibration on training data only)."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from .ensemble import ENSEMBLES, fit_ensemble


def make_classifier(name: str):
    if name == "lr":
        return LogisticRegression(penalty="l2", C=1.0, class_weight="balanced", max_iter=5000)
    if name == "svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=3,
                                      class_weight="balanced", random_state=config.SEED, n_jobs=1)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=15)
    if name == "nb":
        return GaussianNB(priors=[0.5, 0.5])
    raise ValueError(name)


def build_pipeline(n_main: int, n_mfcc: int, model: str, scaler_cls=StandardScaler, pca_cls=PCA) -> Pipeline:
    """Columns 0..n_main-1: interpretable features; next n_mfcc: MFCC stats (PCA-compressed)."""
    main_idx = list(range(n_main))
    if n_mfcc:
        mfcc_idx = list(range(n_main, n_main + n_mfcc))
        prep = ColumnTransformer([
            ("main", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", scaler_cls())]), main_idx),
            ("mfcc", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", scaler_cls()),
                               ("pca", pca_cls(n_components=min(config.MFCC_PCA_COMPONENTS, n_mfcc),
                                               random_state=config.SEED)),
                               ("sc2", scaler_cls())]), mfcc_idx),
        ])
    else:
        prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", scaler_cls())])
    return Pipeline([("prep", prep), ("clf", make_classifier(model))])


def inner_splits(y, groups, seed):
    n_groups_min = min(len(set(groups[y == c])) for c in (0, 1))
    k = max(2, min(config.INNER_FOLDS, n_groups_min))
    return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, groups))


def balanced_weights(y, groups=None):
    """Each class gets equal total weight; within a class each speaker gets equal weight."""
    y = np.asarray(y)
    w = np.ones(len(y), float)
    if groups is not None:
        groups = np.asarray(groups)
        for g in np.unique(groups):
            m = groups == g
            w[m] = 1.0 / m.sum()
    for c in (0, 1):
        m = y == c
        if m.any():
            w[m] = w[m] / w[m].sum() * len(y) / 2
    return w


def fit_model(X, y, groups, n_main, n_mfcc, model, seed=config.SEED, tune=True,
              scaler_cls=StandardScaler, pca_cls=PCA, return_tuned=False):
    """Grid search (grouped inner CV, AUC) + sigmoid calibration (same grouped inner splits).

    Calibration uses class- and speaker-balanced weights, so P(PD) is expressed for equal priors.
    ``model`` may also be an ensemble name (see ``src/ensemble.py``).
    """
    if model in ENSEMBLES:
        return fit_ensemble(model, X, y, groups, n_main, n_mfcc, seed=seed, tune=tune,
                            scaler_cls=scaler_cls, pca_cls=pca_cls)
    y, groups = np.asarray(y), np.asarray(groups)
    pipe = build_pipeline(n_main, n_mfcc, model, scaler_cls, pca_cls)
    splits = inner_splits(y, groups, seed)
    best = pipe
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = config.PARAM_GRIDS.get(model)
        if tune and grid:
            gs = GridSearchCV(pipe, grid, cv=splits, scoring="roc_auc", refit=False, n_jobs=1, error_score=0.5)
            gs.fit(X, y)
            best = clone(pipe).set_params(**gs.best_params_)
        cal = CalibratedClassifierCV(best, method="sigmoid", cv=splits)
        cal.fit(X, y, sample_weight=balanced_weights(y, groups))
    return (cal, best, splits) if return_tuned else cal


def fit_plain(X, y, groups, n_main, n_mfcc, model, seed=config.SEED):
    """Tuned (not calibrated) pipeline refit on all rows; used to inspect the final model."""
    y, groups = np.asarray(y), np.asarray(groups)
    pipe = build_pipeline(n_main, n_mfcc, model)
    grid = config.PARAM_GRIDS.get(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if grid:
            gs = GridSearchCV(pipe, grid, cv=inner_splits(y, groups, seed), scoring="roc_auc",
                              refit=True, n_jobs=1, error_score=0.5)
            gs.fit(X, y)
            return gs.best_estimator_, gs.best_params_
        return pipe.fit(X, y), {}
