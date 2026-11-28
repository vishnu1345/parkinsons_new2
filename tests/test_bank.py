"""Checks on the built feature bank (skipped until scripts/preprocess_all.py has run)."""
from src import config


def test_every_speaker_has_three_clean_windows(bank, meta):
    o = bank[bank.cond == "orig"]
    assert set(o.pid) == set(meta.speaker_id)
    assert (o.groupby("pid").size() == config.N_WINDOWS).all()


def test_noise_matching_only_hindi_hc_with_hindi_pd_donors(bank, meta):
    m = bank[bank.cond.isin(["matched", "matched_aug"])]
    lang = meta.set_index("speaker_id")
    assert set(lang.loc[m.pid, "language"]) == {"hindi"}
    assert set(lang.loc[m.pid, "y"]) == {0}
    assert set(lang.loc[m.donor, "language"]) == {"hindi"}
    assert set(lang.loc[m.donor, "y"]) == {1}
    # every Hindi HC x every Hindi PD donor x 3 versions x 3 windows
    assert len(m) == 9 * 13 * config.N_VERSIONS * config.N_WINDOWS


def test_noise_matching_reduces_hindi_gap(bank, meta):
    y = meta.set_index("speaker_id").y
    o = bank[bank.cond == "orig"].groupby("pid").noise_floor_db.mean()
    hi_pd = [p for p in o.index if p.startswith("hi_pd")]
    hi_hc = [p for p in o.index if p.startswith("hi_hc")]
    m = bank[bank.cond == "matched"].groupby("pid").noise_floor_db.mean()
    before = o[hi_pd].median() - o[hi_hc].median()
    after = o[hi_pd].median() - m[hi_hc].median()
    assert abs(after) < abs(before)
    assert (y[hi_pd] == 1).all()
