import numpy as np

from src import config
from src.audio_io import load_audio
from src.qc import run_qc


def test_real_recording_not_rejected(pd_file):
    assert run_qc(load_audio(pd_file))["status"] in ("pass", "warn")


def test_rejects_one_second_clip(pd_file):
    y = load_audio(pd_file)[: config.SR]
    r = run_qc(y)
    assert r["status"] == "fail"
    assert any("too short" in s for s in r["reasons"])


def test_rejects_silent_clip():
    r = run_qc(np.zeros(5 * config.SR, np.float32))
    assert r["status"] == "fail"
    assert any("silent" in s for s in r["reasons"])


def test_rejects_clipped_clip(hc_file):
    y = np.clip(load_audio(hc_file) * 30, -1, 1)
    r = run_qc(y)
    assert r["status"] == "fail"
    assert any("clipping" in s.lower() for s in r["reasons"])


def test_rejects_noise_without_speech():
    y = (np.random.default_rng(0).standard_normal(5 * config.SR) * 0.05).astype(np.float32)
    assert run_qc(y)["status"] == "fail"
