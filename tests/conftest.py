import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


@pytest.fixture(scope="session")
def meta():
    from src.dataset import load_metadata
    return load_metadata()


@pytest.fixture(scope="session")
def pd_file():
    return config.DATA_ROOT / "PD" / "hi_pd_2.wav"


@pytest.fixture(scope="session")
def hc_file():
    return config.DATA_ROOT / "HC" / "hi_hc_1npd.wav"


@pytest.fixture(scope="session")
def bank():
    import pandas as pd
    from src.bank import BANK_PATH
    if not BANK_PATH.exists():
        pytest.skip("feature bank not built yet (run scripts/preprocess_all.py)")
    return pd.read_csv(BANK_PATH).fillna({"donor": ""})
