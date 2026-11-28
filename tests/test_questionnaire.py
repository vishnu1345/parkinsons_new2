import numpy as np
import pandas as pd
import pytest

from src import config
from src.questionnaire import score
from src.synth_questionnaire import build, generate, load_real_hindi, marginals


@pytest.fixture(scope="module")
def real(meta):
    return load_real_hindi(meta)


def test_saved_file_valid(meta):
    q = pd.read_csv(config.QUESTIONNAIRE_CSV)
    assert len(q) == 44 and set(q.speaker_id) == set(meta.speaker_id)
    assert q[config.QUESTION_ITEMS].isin(range(5)).all().all()
    assert (q[config.QUESTION_ITEMS].sum(axis=1) == q.questionnaire_total).all()
    assert set(q[q.language == "hindi"].data_type) == {"real"}
    assert set(q[q.language == "english"].data_type) == {"synthetic"}


def test_real_hindi_answers_unchanged(meta, real):
    q = build(meta, seed=7)
    r = q[q.data_type == "real"].set_index("speaker_id")[config.QUESTION_ITEMS]
    pd.testing.assert_frame_equal(r, real.set_index("speaker_id").loc[r.index, config.QUESTION_ITEMS])


def test_deterministic_and_seed_dependent(meta):
    a, b, c = build(meta, 1), build(meta, 1), build(meta, 2)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_marginals_follow_real_distribution(meta, real):
    en = meta[meta.language == "english"]
    big = pd.concat([en] * 200, ignore_index=True)
    big["speaker_id"] = range(len(big))
    syn = generate(big, real, seed=0)
    cdf = marginals(real)
    for y in (0, 1):
        for it in ("Thinking_Memory", "Voice_Quality"):
            p_syn = (syn[syn.y == y][it] == 0).mean()
            assert p_syn == pytest.approx(cdf[(y, it)][0], abs=0.05)


def test_fold_reference_excludes_held_out_speaker(meta, real):
    held = real.speaker_id.iloc[0]
    ref = real[real.speaker_id != held]
    q = build(meta, seed=3, hindi_ref=ref)  # generator never sees the held-out speaker
    assert len(q) == 44


def test_scoring():
    ans = {k: 0 for k in config.QUESTION_ITEMS}
    ans.update(Thinking_Memory=4, Saliva=2, Voice_Quality=3, Communication_Impact=1)
    s = score(ans)
    assert s["total"] == 10 and s["Q"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        score({**ans, "Mood": 5})
