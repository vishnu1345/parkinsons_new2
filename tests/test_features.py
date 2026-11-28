import numpy as np

from src import config
from src.audio_io import load_audio
from src.features import extract_window_features
from src.preprocess import make_windows, preprocess, window_starts


def test_windowing_equal_for_all_lengths():
    sr = config.SR
    assert window_starts(6 * sr) == [0, int(1.5 * sr), 3 * sr]
    for secs in (3.5, 4.0, 5.9, 6.0):
        w = make_windows(np.zeros(int(secs * sr), np.float32))
        assert len(w) == config.N_WINDOWS
        assert all(len(x) == 3 * sr for x in w)


def test_preprocess_crops_to_six_seconds(pd_file):
    y = preprocess(load_audio(pd_file))
    assert abs(len(y) / config.SR - config.CROP_SECONDS) < 0.01
    assert np.max(np.abs(y)) <= config.PEAK_LIMIT + 1e-6


def test_english_clip_cropped_too():
    y = preprocess(load_audio(config.DATA_ROOT / "HC" / "en_hc_ID00.wav"))
    assert abs(len(y) / config.SR - config.CROP_SECONDS) < 0.01


def test_synthetic_vowel_pitch():
    sr = config.SR
    t = np.arange(3 * sr) / sr
    f0 = 150 * 2 ** (0.5 * np.sin(2 * np.pi * 4 * t) / 12)  # +-0.5 semitone vibrato
    phase = 2 * np.pi * np.cumsum(f0) / sr
    y = sum(np.sin(k * phase) / k for k in range(1, 8)).astype(np.float32) * 0.1
    f = extract_window_features(y, mfcc=False)
    assert 140 < f["f0_median_hz"] < 160
    assert 0.2 < f["f0_sd_st"] < 0.6
    assert f["jitter_local"] < 0.01 and f["jitter_ppq5"] < 0.01
    assert f["hnr"] > 15


def test_real_window_features_finite(hc_file):
    w = make_windows(preprocess(load_audio(hc_file)))[0]
    f = extract_window_features(w)
    for k in config.ACOUSTIC_FEATURES + config.MFCC_FEATURES:
        assert np.isfinite(f[k]), k
