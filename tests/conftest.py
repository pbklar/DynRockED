import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEST_DATA = ROOT / "test_data"


@pytest.fixture(scope="session")
def baseline():
    """Numbers produced by the OLD DynRock code on the same test data (tests/reference/make_old_baseline.py)."""
    return json.loads((Path(__file__).parent / "reference" / "old_dynrock_baseline.json").read_text())


@pytest.fixture(scope="session")
def jana_ds():
    from dynrocked import Session
    s = Session()
    ids = s.load(TEST_DATA / "6-Lens.m40")
    return s.datasets[ids[0]]


@pytest.fixture(scope="session")
def cif_ds():
    from dynrocked import Session
    s = Session()
    ids = s.load(TEST_DATA / "e21-crot-030_dead_dyn.cif_pets")
    return s.datasets[ids[0]]
