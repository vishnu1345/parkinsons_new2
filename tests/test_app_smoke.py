"""Smoke tests: the inference function the app calls, the Yes/No routing, and the app itself."""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src import config
from src.inference import decide, run_screening

ANSWERS = {k: v for k, v in zip(config.QUESTION_ITEMS, [1, 0, 2, 0, 1, 0, 2, 1, 0, 1])}
pytestmark = pytest.mark.skipif(not config.FUSED_MODEL_PATH.exists(), reason="run train_all.py first")


@pytest.fixture(scope="module")
def models():
    from src.inference import load_models
    return load_models()


def _check(res):
    assert res["pdf"][:4] == b"%PDF" and len(res["pdf"]) > 2000
    assert res["decision"]["band"] in ("Yes", "No")
    assert 0 <= res["decision"]["score"] <= 1


def test_fused_on_pd_and_healthy(models, pd_file, hc_file):
    for f in (pd_file, hc_file):
        res = run_screening(f, ANSWERS, "hindi", models, participant_id="TEST")
        _check(res)
        assert res["speech"]["p_speech"] is not None and res["p_fused"] is not None
        assert res["decision"]["inputs_used"] == "speech + questionnaire"
        assert res["decision"]["threshold"] == config.DECISION_THRESHOLD


def test_qc_fail_falls_back_to_questionnaire(models, tmp_path):
    p = tmp_path / "short.wav"
    sf.write(p, np.zeros(config.SR, np.float32), config.SR)
    res = run_screening(p, ANSWERS, "english", models)
    _check(res)
    assert res["speech"]["p_speech"] is None and res["p_fused"] is None
    assert res["decision"]["inputs_used"].startswith("questionnaire only")
    assert res["decision"]["threshold"] == config.Q_ONLY_THRESHOLD


def test_speech_only(models, hc_file):
    res = run_screening(hc_file, None, "hindi", models)
    _check(res)
    assert res["decision"]["inputs_used"].startswith("speech only")


def test_unknown_language_rejected(models, hc_file):
    with pytest.raises(ValueError):
        run_screening(hc_file, ANSWERS, "french", models, make_pdf=False)


def test_decide_cut_offs():
    q = {"Q": 0.25}
    assert decide(None, None, q)["band"] == "Yes"
    assert decide(0.49, None, None)["band"] == "No" and decide(0.5, None, None)["band"] == "Yes"
    assert decide(0.9, 0.3, q)["band"] == "No"          # fused probability decides when present
    with pytest.raises(ValueError):
        decide(None, None, None)


def test_streamlit_app_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(config.ROOT) / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("Parkinson" in t.value for t in at.title)
    at.radio(key="Voice_Quality").set_value(3)
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("Signs of Parkinson" in m.value for m in at.markdown)
    assert any("questionnaire only" in m.value for m in at.markdown)
