import pytest
import torch

from src.model import MultiExitModel, from_pretrained
from tests.conftest import TINY
from tests.test_encoder import IDS, MASK


def build(exits=(1, 2, 3), classes=5):
    torch.manual_seed(1)
    return MultiExitModel(TINY, classes, exits).eval()


@pytest.mark.parametrize("exits", [(), (2, 1, 3), (1, 1, 3), (0, 3), (1, 2)])
def test_exits_must_rise_and_end_at_the_last_layer(exits):
    with pytest.raises(ValueError):
        MultiExitModel(TINY, 5, exits)


def test_every_exit_scores_every_intent():
    logits, cls = build()(IDS, MASK)
    assert logits.shape == (3, 3, 5) and cls.shape == (3, 3, TINY.hidden)


@pytest.mark.parametrize("exits", [(1, 2, 3), (2, 3)])
def test_stopping_early_gives_the_same_answer_as_running_every_layer(exits):
    model = build(exits)
    with torch.no_grad():
        everything, _ = model(IDS[:1])
    for position, layer in enumerate(exits):
        logits, depth = model.run_until(IDS[:1], lambda at, *_: at == position)
        assert depth == layer
        torch.testing.assert_close(logits, everything[:, position])


def test_stopping_early_skips_the_remaining_layers():
    model = build()
    ran = []
    for index, layer in enumerate(model.encoder.layers):
        layer.register_forward_hook(lambda *_, index=index: ran.append(index))
    model.run_until(IDS[:1], lambda at, *_: True)
    assert ran == [0]


def test_a_rule_that_never_stops_answers_at_the_last_exit():
    model = build()
    asked = []
    logits, depth = model.run_until(IDS[:1], lambda at, *_: asked.append(at) or False)
    assert depth == 3 and asked == [0, 1]
    with torch.no_grad():
        torch.testing.assert_close(logits, model(IDS[:1])[0][:, -1])


def test_the_rule_sees_the_exit_scores_and_cls_vector():
    model = build()
    seen = {}
    model.run_until(IDS[:1], lambda at, logits, cls: seen.update(logits=logits, cls=cls) or True)
    with torch.no_grad():
        logits, cls = model(IDS[:1])
    torch.testing.assert_close(seen["logits"], logits[:, 0])
    torch.testing.assert_close(seen["cls"], cls[:, 0])


def test_a_pretrained_model_keeps_bert_and_starts_every_exit_from_its_pooler(tiny_bert):
    reference, path = tiny_bert
    model = from_pretrained(path, classes=5, exits=(1, 2, 3), config=TINY).eval()
    expected = reference(input_ids=IDS, attention_mask=MASK.long())
    with torch.no_grad():
        _, cls = model(IDS, MASK)
        torch.testing.assert_close(cls[:, -1], expected.last_hidden_state[:, 0], atol=1e-5, rtol=1e-4)
        for head in model.exits:
            torch.testing.assert_close(torch.tanh(head.pool(cls[:, -1])), expected.pooler_output, atol=1e-5, rtol=1e-4)


def test_a_shallow_model_keeps_only_its_own_layers(tiny_bert):
    model = from_pretrained(tiny_bert[1], classes=5, exits=(2,), config=TINY)
    assert len(model.encoder.layers) == 2 and model.exit_layers == (2,)
