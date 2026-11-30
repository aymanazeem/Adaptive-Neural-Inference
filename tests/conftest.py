import pytest

from src import config


@pytest.fixture
def sample_path():
    """A tiny file in CLINC150's format, written for these tests: 3 intents and a few out-of-scope requests."""
    return config.FIXTURES_DIR / "clinc_sample.json"
