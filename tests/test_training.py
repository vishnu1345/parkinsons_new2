"""Leakage and fold-construction tests for the training stage."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluate import Data, cv_predict, loho_splits, permuted_labels
from src.train import balanced_weights


@pytest.fixture(scope="module")
def data(bank):
    spk = pd.read_csv(config.CACHE_DIR / "speakers.csv")
    return Data(bank, spk, pd.read_csv(config.QUESTIONNAIRE_CSV))


MAIN = ["jitter_local", "cpps", "intensity_sd"]


def test_loho_only_hindi_tested_english_always_trained(data):
    splits = loho_splits(data)
    assert len(splits) == 22
    for train, test in splits:
        assert len(test) == 1 and data.lang[test[0]] == "hindi"
        assert set(data.english) <= set(train) and test[0] not in train


def test_noise_donors_from_training_fold_only(data):
    for i, (train, test) in enumerate(loho_splits(data)):
        itr, ite = data.fold_rows(train, test, "mitigated", f"t{i}")
        donors = set(data.df.loc[itr, "donor"]) | set(data.df.loc[ite, "donor"])
        donors.discard("")
        assert test[0] not in donors
        assert all(data.lang[d] == "hindi" and data.status[d] == 1 for d in donors)
        assert set(data.df.loc[itr, "pid"]).isdisjoint(test)
        assert set(data.df.loc[ite, "pid"]) == set(test)


def test_language_normalisation_fitted_on_training_rows(data):
    train, test = loho_splits(data)[0]
    _, folds = cv_predict(data, MAIN, [], "lr", [(train, test)], "mitigated", return_folds=True, tune=False)
    f = folds[0]
    itr, _ = data.fold_rows(train, test, "mitigated", "loho-0")
    tr = data.df.loc[itr]
    mu, _ = f["norm"].stats_["hindi"]
    expect = tr[tr.language == "hindi"][MAIN].mean()
    np.testing.assert_allclose(mu[MAIN].to_numpy(), expect.to_numpy())
    assert test[0] not in f["train_pids"]


def test_permutation_keeps_language_balance(data):
    perm = permuted_labels(data, 123)
    for grp in (data.hindi, data.english):
        assert sum(perm[p] for p in grp) == sum(data.status[p] for p in grp)
    assert perm != {p: data.status[p] for p in data.pids}


def test_balanced_weights_equal_per_class_and_speaker():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    g = np.array(["a", "a", "b", "c", "c", "c", "c", "d"])
    w = balanced_weights(y, g)
    assert w[y == 1].sum() == pytest.approx(w[y == 0].sum())
    assert w[g == "c"].sum() == pytest.approx(w[g == "d"].sum())


def test_ensembles_soft_vote_and_top2_from_training_only(data):
    from src.ensemble import SoftVote
    train, test = loho_splits(data)[0]
    for kind, n in (("ens_all", 5), ("ens_top2", 2)):
        p, folds = cv_predict(data, MAIN, [], kind, [(train, test)], "mitigated", return_folds=True, tune=False)
        m = folds[0]["model"]
        assert isinstance(m, SoftVote) and len(m.names) == n
        assert 0.0 <= p.iloc[0] <= 1.0
        # the soft vote is the plain mean of the members' calibrated probabilities
        X = folds[0]["test_X"]
        expect = np.mean([mm.predict_proba(X)[:, 1] for mm in m.members], axis=0)
        np.testing.assert_allclose(m.predict_proba(X)[:, 1], expect)
    # top-2 ranking only ever saw training speakers: re-fitting on the same training rows gives the same pair
    _, f2 = cv_predict(data, MAIN, [], "ens_top2", [(train, test)], "mitigated", return_folds=True, tune=False)
    assert f2[0]["model"].names == m.names and set(m.inner_ba) == {"lr", "svm", "rf", "knn", "nb"}
