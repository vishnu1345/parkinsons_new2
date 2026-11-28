"""Fit the final (deployable) models on all 44 speakers with the same in-fold recipe."""
from __future__ import annotations

import datetime as dt

import joblib
import numpy as np

from . import config
from .ensemble import ENSEMBLES
from .normalize import LanguageZScore
from .train import fit_model, fit_plain


def training_frame(data, mode="mitigated"):
    itr, _ = data.fold_rows(data.pids, [], mode, "final")
    return data.df.loc[itr]


def fit_final(data, main, mfcc, model, name, extra=None, save_path=None) -> dict:
    main, mfcc = list(main), list(mfcc)
    cols = main + mfcc
    ftr = training_frame(data)
    norm = LanguageZScore(cols).fit(ftr)
    z = norm.transform(ftr)
    X, y, g = z[cols].to_numpy(float), z.y.to_numpy(int), z.pid.to_numpy()
    cal = fit_model(X, y, g, len(main), len(mfcc), model)
    importance = {}
    if model in ENSEMBLES:
        params = {"members": cal.names, "inner_ba": cal.inner_ba}
        clf = None
    else:
        plain, params = fit_plain(X, y, g, len(main), len(mfcc), model)
        clf = plain.named_steps["clf"]
    if hasattr(clf, "coef_") and not mfcc:
        importance = dict(zip(cols, np.round(clf.coef_.ravel(), 3).tolist()))
    elif hasattr(clf, "feature_importances_") and not mfcc:
        importance = dict(zip(cols, np.round(clf.feature_importances_, 3).tolist()))
    # healthy reference range per language (speaker means of clean windows) for the app/report
    o = data.df[data.df.cond == "orig"].groupby("pid")[cols].mean()
    ref = {}
    for lang in config.LANGUAGES:
        hc = [p for p in data.pids if data.lang[p] == lang and data.status[p] == 0]
        ref[lang] = {f: (float(o.loc[hc, f].quantile(.1)), float(o.loc[hc, f].quantile(.9))) for f in cols}
    bundle = {"name": name, "model": model, "main": main, "mfcc": mfcc, "norm": norm, "calibrated": cal,
              "best_params": params, "importance": importance, "healthy_ref": ref,
              "trained": dt.date.today().isoformat(), "n_speakers": len(data.pids),
              "n_rows": len(ftr), **(extra or {})}
    if save_path is not None:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, save_path)
    return bundle
