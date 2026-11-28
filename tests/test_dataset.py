import pytest

from src import config
from src.dataset import ValidationError, validate


def test_dataset_valid(meta):
    info = validate(meta)
    assert info["n_speakers"] == 44
    assert info["counts"] == {"english_HC": 9, "english_PD": 13, "hindi_HC": 9, "hindi_PD": 13}


def test_language_does_not_predict_label(meta):
    r = meta.groupby("language").y.mean()
    assert r["hindi"] == pytest.approx(r["english"])


def test_validation_reports_problems(meta):
    bad = meta.copy()
    bad.loc[0, "label_int"] = 0
    bad = bad.iloc[:-1]
    with pytest.raises(ValidationError) as e:
        validate(bad)
    msg = str(e.value)
    assert "does not match label_int" in msg and "not in metadata.csv" in msg
