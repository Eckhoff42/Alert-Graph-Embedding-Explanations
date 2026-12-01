import matplotlib
import pytest

matplotlib.use("Agg")

DATASET = "dataset/russellmitchell_test.json"


@pytest.fixture(scope="session")
def test_dataset():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / DATASET
    if not path.exists():
        pytest.skip(f"dataset not available: {path}")
    return path
