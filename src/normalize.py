"""Per-language feature normalisation (fit on training rows only, then applied to test rows).

Hindi (hospital, read speech) and English (KCL, spontaneous dialogue) differ in language, task,
microphone and room. Pooling raw features would let a model learn "which corpus" instead of
"PD or not". Each feature is therefore z-scored within its language before pooling.

mode="all": centre/scale with all training speakers of that language (default).
mode="hc":  centre/scale with the training *healthy* speakers of that language only
            (values then read as "how far from healthy speakers of the same language").
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class LanguageZScore:
    def __init__(self, features, mode: str = "all", lang_col: str = "language", min_n: int = 3):
        if mode not in ("all", "hc"):
            raise ValueError("mode must be 'all' or 'hc'")
        self.features, self.mode, self.lang_col, self.min_n = list(features), mode, lang_col, min_n

    def fit(self, df: pd.DataFrame, y=None):
        ref = df if self.mode == "all" else df[np.asarray(y if y is not None else df["y"]) == 0]
        self.stats_ = {}
        for lang, sub in ref.groupby(self.lang_col):
            X = sub[self.features].astype(float)
            if len(X) < self.min_n:
                raise ValueError(f"only {len(X)} reference rows for language '{lang}'")
            sd = X.std(ddof=0).replace(0, np.nan).fillna(1.0)
            self.stats_[lang] = (X.mean(), sd)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.features] = out[self.features].astype(float)
        for lang, idx in df.groupby(self.lang_col).groups.items():
            if lang not in self.stats_:
                raise ValueError(f"language '{lang}' was not seen when fitting")
            mu, sd = self.stats_[lang]
            out.loc[idx, self.features] = (df.loc[idx, self.features].astype(float) - mu) / sd
        return out

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(df, y).transform(df)
