import pytest

from tests.helpers import SAMPLE, build_tokenizer, save_tiny_bert


@pytest.fixture
def sample_path():
    """A tiny file in CLINC150's format, written for these tests: 3 intents and a few out-of-scope requests."""
    return SAMPLE


@pytest.fixture
def tokenizer_path(tmp_path):
    return build_tokenizer(tmp_path)


@pytest.fixture
def tiny_bert(tmp_path):
    return save_tiny_bert(tmp_path)
