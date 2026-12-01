import numpy as np
import pytest
import torch

from src import config
from src.data import OOS_LABEL, load
from src.model import MultiExitModel
from src.predict import evaluation_sets, exit_outputs, predict
from src.tokens import load_tokenizer, pad, pieces
from tests.conftest import TINY


@pytest.fixture
def setup(sample_path, tokenizer_path):
    torch.manual_seed(0)
    return MultiExitModel(TINY, 3, (1, 2, 3)).eval(), load(sample_path), load_tokenizer(tokenizer_path, 64)


def test_outputs_come_back_in_the_order_the_requests_went_in(setup):
    model, data, tokenizer = setup
    rows = pieces(tokenizer, data.test.texts)
    logits, cls = exit_outputs(model, rows, torch.device("cpu"), batch_size=4)
    for i, row in enumerate(rows):
        with torch.no_grad():
            alone_logits, alone_cls = model(*pad([row]))
        torch.testing.assert_close(logits[i], alone_logits[0], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(cls[i], alone_cls[0], atol=1e-5, rtol=1e-4)


def test_the_typo_sets_reuse_the_test_labels_with_slipped_text(sample_path):
    sets = evaluation_sets(load(sample_path))
    assert list(sets) == ["val", "test"] + [f"typos_{rate}" for rate in config.TYPO_RATES]
    for rate in config.TYPO_RATES:
        assert sets[f"typos_{rate}"].labels == sets["test"].labels
    assert sets["typos_0.2"].texts != sets["test"].texts


def test_every_set_gets_each_exits_logits_and_distances(setup):
    model, data, tokenizer = setup
    outputs, fitted = predict(model, data, tokenizer, torch.device("cpu"))
    assert outputs["exits"].tolist() == [1, 2, 3]
    assert outputs["test_logits"].shape == (13, 3, 3) and outputs["test_mahalanobis"].shape == (13, 3)
    assert (outputs["test_mahalanobis"] >= 0).all()
    assert (outputs["test_labels"] == OOS_LABEL).sum() == 4
    assert outputs["val_pieces"].min() >= 3
    assert fitted["means"].shape == (3, 3, TINY.hidden) and fitted["whiten"].shape == (3, TINY.hidden, TINY.hidden)
    assert np.isfinite(outputs["typos_0.1_mahalanobis"]).all()
