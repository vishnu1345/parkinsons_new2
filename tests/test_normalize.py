import numpy as np
import pandas as pd
import pytest

from src.normalize import LanguageZScore


def _df():
    rng = np.random.default_rng(0)
    hi = pd.DataFrame({"a": rng.normal(10, 2, 20), "language": "hindi", "y": [0, 1] * 10})
    en = pd.DataFrame({"a": rng.normal(-5, 0.5, 20), "language": "english", "y": [0, 1] * 10})
    return pd.concat([hi, en], ignore_index=True)


def test_per_language_zero_mean_unit_sd():
    z = LanguageZScore(["a"]).fit_transform(_df())
    for _, g in z.groupby("language"):
        assert g.a.mean() == pytest.approx(0, abs=1e-9)
        assert g.a.std(ddof=0) == pytest.approx(1)


def test_fit_on_train_only_applies_train_stats():
    df = _df()
    train, test = df.iloc[1:], df.iloc[:1]
    n = LanguageZScore(["a"]).fit(train)
    mu, sd = n.stats_["hindi"]
    out = n.transform(test)
    assert out.a.iloc[0] == pytest.approx((test.a.iloc[0] - mu["a"]) / sd["a"])


def test_hc_reference_mode():
    df = _df()
    z = LanguageZScore(["a"], mode="hc").fit_transform(df, df.y)
    for _, g in z.groupby("language"):
        assert g[g.y == 0].a.mean() == pytest.approx(0, abs=1e-9)


def test_unseen_language_raises():
    df = _df()
    n = LanguageZScore(["a"]).fit(df[df.language == "hindi"])
    with pytest.raises(ValueError):
        n.transform(df)
