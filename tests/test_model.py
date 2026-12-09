import pytest
import torch

from src.model import MultiExitModel, from_pretrained
from tests.helpers import TINY, reference_config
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
        assert torch.equal(logits, everything[:, position])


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
        assert torch.equal(logits, model(IDS[:1])[0][:, -1])


def test_answering_returns_the_cls_vector_the_answering_exit_read():
    model = build()
    with torch.no_grad():
        _, cls = model(IDS[:1])
    for position in range(3):
        _, seen, depth = model.answer(IDS[:1], lambda at, *_: at == position)
        assert depth == position + 1 and torch.equal(seen, cls[:, position])


def confident(threshold):
    """A batched rule: stop the requests whose top probability reaches `threshold`."""
    return lambda position, logits, cls: torch.softmax(logits, dim=-1).max(dim=-1).values >= threshold


def test_a_shrinking_batch_answers_each_request_as_it_would_alone():
    model = build()
    with torch.no_grad():
        first = torch.softmax(model(IDS, MASK)[0][:, 0], dim=-1).max(dim=-1).values
    for threshold in (0.0, (first.min() + first.max()).item() / 2, 1.1):  # all stop, some stop, none stop early
        stop = confident(threshold)
        logits, cls, layers, _ = model.run_batch_until(IDS, MASK, stop)
        for row in range(len(IDS)):
            alone = IDS[row : row + 1, MASK[row]]
            expected_logits, expected_cls, depth = model.answer(alone, lambda *seen: bool(stop(*seen)[0]))
            assert layers[row] == depth, (threshold, row)
            torch.testing.assert_close(logits[row], expected_logits[0], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(cls[row], expected_cls[0], atol=1e-5, rtol=1e-4)
        if 0.0 < threshold < 1.0:
            assert layers.min() == 1 and layers.max() > 1  # the batch shrank part way


def test_the_batch_shrinks_as_requests_finish_and_declines_are_made_where_they_stop():
    model = build()
    with torch.no_grad():
        first = torch.softmax(model(IDS, MASK)[0][:, 0], dim=-1).max(dim=-1).values
    seen = []
    for layer in model.encoder.layers:
        layer.register_forward_hook(lambda module, args, output: seen.append(output.shape[0]))
    asked = []
    decline = lambda position, logits, cls: asked.append((position, len(logits))) or torch.full((len(logits),), position == 0)  # noqa: E731
    _, _, layers, declined = model.run_batch_until(IDS, MASK, confident((first.min() + first.max()).item() / 2), decline)
    stopped_early = int((layers == 1).sum())
    assert seen[0] == 3 and seen[1] == 3 - stopped_early < 3  # the layers above the first exit run on fewer requests
    assert asked[0] == (0, stopped_early) and sum(n for _, n in asked) == 3
    assert torch.equal(declined, layers == 1)  # each request was declined at the exit that answered it


def test_without_a_rule_only_the_last_exit_runs():
    model = build()
    ran = []
    for index, head in enumerate(model.exits):
        head.register_forward_hook(lambda *_, index=index: ran.append(index))
    logits, _, depth = model.answer(IDS[:1], None)
    model.run_batch_until(IDS, MASK, None)
    model.run_batch_until(IDS, MASK, lambda *_: None)  # every exit runs, but nothing is read back or stopped
    assert depth == 3 and ran == [2, 2, 0, 1, 2]
    with torch.no_grad():
        assert torch.equal(logits, model(IDS[:1])[0][:, -1])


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


def test_the_last_exit_scores_requests_as_berts_own_classifier_does(tiny_bert):
    from safetensors.torch import load_file
    from transformers import BertForSequenceClassification

    _, path = tiny_bert
    model = from_pretrained(path, classes=5, exits=(1, 2, 3), config=TINY).eval()
    reference = BertForSequenceClassification(reference_config(num_labels=5)).eval()
    missing, _ = reference.load_state_dict(load_file(str(path)), strict=False)
    assert set(missing) == {"classifier.weight", "classifier.bias"}
    reference.classifier.load_state_dict(model.exits[-1].out.state_dict())
    with torch.no_grad():
        logits, _ = model(IDS, MASK)
        expected = reference(input_ids=IDS, attention_mask=MASK.long()).logits
    assert (logits[:, -1] - expected).abs().max() < 1e-5


def test_a_shallow_model_keeps_bert_s_first_layers_in_order(tiny_bert):
    reference, path = tiny_bert
    model = from_pretrained(path, classes=5, exits=(2,), config=TINY).eval()
    assert len(model.encoder.layers) == 2 and model.exit_layers == (2,)
    with torch.no_grad():
        _, cls = model(IDS, MASK)
        expected = reference(input_ids=IDS, attention_mask=MASK.long(), output_hidden_states=True).hidden_states[2]
    assert (cls[:, 0] - expected[:, 0]).abs().max() < 1e-5


def test_running_until_an_exit_takes_one_unpadded_request_with_dropout_off():
    model = build()
    with pytest.raises(ValueError, match="one request"):
        model.run_until(IDS[:2], lambda *_: True)
    with pytest.raises(ValueError, match="padding"):
        model.run_until(IDS[1:2], lambda *_: True)  # this row ends in padding
    model.train()
    with pytest.raises(ValueError, match="eval"):
        model.run_until(IDS[:1], lambda *_: True)


def test_a_model_without_exits_is_refused(tiny_bert):
    with pytest.raises(ValueError, match="at least one exit"):
        from_pretrained(tiny_bert[1], classes=5, exits=(), config=TINY)
