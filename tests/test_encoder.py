import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from src import config
from src.encoder import Encoder, EncoderConfig, pretrained_state
from src.tokens import encode, load_tokenizer
from tests.conftest import TINY

IDS = torch.tensor([[2, 17, 41, 8, 99, 3], [2, 64, 3, 0, 0, 0], [2, 5, 6, 7, 8, 3]])
MASK = IDS != 0


def run(encoder, ids, mask):
    hidden = [encoder.embeddings(ids)]
    for layer in encoder.layers:
        hidden.append(layer(hidden[-1], mask))
    return hidden


def test_every_layer_matches_the_reference_bert(tiny_bert):
    reference, path = tiny_bert
    encoder = Encoder(TINY).eval()
    state, pooler = pretrained_state(path, TINY.layers)
    encoder.load_state_dict(state)
    expected = reference(input_ids=IDS, attention_mask=MASK.long(), output_hidden_states=True)
    with torch.no_grad():
        mine = run(encoder, IDS, MASK)
    for layer, (got, want) in enumerate(zip(mine, expected.hidden_states)):
        assert (got - want)[MASK].abs().max() < 1e-5, f"layer {layer}"
    pooled = torch.tanh(mine[-1][:, 0] @ pooler["weight"].T + pooler["bias"])
    assert (pooled - expected.pooler_output).abs().max() < 1e-5


def test_padding_does_not_change_a_request(tiny_bert):
    _, path = tiny_bert
    encoder = Encoder(TINY).eval()
    encoder.load_state_dict(pretrained_state(path, TINY.layers)[0])
    with torch.no_grad():
        alone = run(encoder, IDS[1:2, :3], None)[-1]
        padded = run(encoder, IDS, MASK)[-1]
    torch.testing.assert_close(padded[1, :3], alone[0], atol=1e-5, rtol=1e-4)


def test_older_weight_names_load_the_same_weights(tiny_bert, tmp_path):
    _, path = tiny_bert
    renamed = {}
    for name, tensor in load_file(str(path)).items():
        name = name.removeprefix("bert.")
        if "LayerNorm" in name:
            name = name.replace(".weight", ".gamma").replace(".bias", ".beta")
        renamed[name] = tensor
    old = tmp_path / "old.safetensors"
    save_file(renamed, str(old))
    for (name, a), (_, b) in zip(sorted(pretrained_state(path, 3)[0].items()), sorted(pretrained_state(old, 3)[0].items())):
        assert torch.equal(a, b), name


def test_a_missing_weight_is_named(tiny_bert, tmp_path):
    _, path = tiny_bert
    weights = load_file(str(path))
    del weights["bert.encoder.layer.1.output.dense.weight"]
    broken = tmp_path / "broken.safetensors"
    save_file(weights, str(broken))
    with pytest.raises(KeyError, match="encoder.layer.1.output.dense.weight"):
        pretrained_state(broken, 3)


def test_only_the_layers_asked_for_are_read(tiny_bert):
    state, _ = pretrained_state(tiny_bert[1], 2)
    assert {name.split(".")[1] for name in state if name.startswith("layers.")} == {"0", "1"}


def test_dropout_acts_while_training_and_never_when_answering(monkeypatch):
    torch.manual_seed(0)
    encoder = Encoder(TINY)
    rates = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(*args, dropout_p=0.0, **kwargs):
        rates.append(dropout_p)
        return real(*args, dropout_p=dropout_p, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    encoder.train()
    assert not torch.equal(run(encoder, IDS, MASK)[-1], run(encoder, IDS, MASK)[-1])
    assert set(rates) == {TINY.dropout}
    rates.clear()
    encoder.eval()
    with torch.no_grad():
        assert torch.equal(run(encoder, IDS, MASK)[-1], run(encoder, IDS, MASK)[-1])
    assert set(rates) == {0.0}


def test_a_request_longer_than_the_position_table_is_refused():
    encoder = Encoder(TINY)
    with pytest.raises(ValueError, match="longer than"):
        encoder.embeddings(torch.ones(1, TINY.max_positions + 1, dtype=torch.long))


CONFIG = config.BERT_FILES["config.json"].path


@pytest.mark.skipif(not CONFIG.exists(), reason="needs BERT's config.json, which `make data` downloads")
def test_the_shape_in_the_settings_is_berts_published_one():
    published = json.loads(CONFIG.read_text())
    assert config.BERT_SHAPE == {
        "vocab_size": published["vocab_size"],
        "hidden": published["hidden_size"],
        "layers": published["num_hidden_layers"],
        "heads": published["num_attention_heads"],
        "intermediate": published["intermediate_size"],
        "max_positions": published["max_position_embeddings"],
        "type_vocab": published["type_vocab_size"],
        "eps": published["layer_norm_eps"],
        "dropout": published["hidden_dropout_prob"],
        "init_std": published["initializer_range"],
    }
    assert published["attention_probs_dropout_prob"] == published["hidden_dropout_prob"]
    assert published["hidden_act"] == "gelu" and published["position_embedding_type"] == "absolute"


REAL = config.BERT_FILES["model.safetensors"].path


@pytest.mark.skipif(not REAL.exists(), reason="needs BERT's published weights, which `make data` downloads")
def test_the_published_bert_matches_the_reference_on_real_requests():
    """Every one of the 13 hidden states, and the pooler, agree with Hugging Face's BERT to within 0.00005."""
    from transformers import BertModel

    reference = BertModel.from_pretrained(config.BERT_DIR).eval()
    encoder = Encoder(EncoderConfig()).eval()
    state, pooler = pretrained_state(REAL, 12)
    encoder.load_state_dict(state)
    tokenizer = load_tokenizer(config.BERT_FILES["tokenizer.json"].path, config.MAX_PIECES)
    requests = [
        "what's my checking account balance",
        "will it rain in paris tomorrow",
        "play some jazz",
        "how do i fix a flat tyre on my bike before work tomorrow morning",
        "transfer fifty pounds from savings into my current account please",
        "hi",
    ]
    ids, mask = encode(tokenizer, requests)
    expected = reference(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True)
    with torch.no_grad():
        mine = run(encoder, ids, mask)
        pooled = torch.tanh(mine[-1][:, 0] @ pooler["weight"].T + pooler["bias"])
    for layer, (got, want) in enumerate(zip(mine, expected.hidden_states)):
        assert (got - want)[mask].abs().max() < 5e-5, f"layer {layer}"
    assert (pooled - expected.pooler_output).abs().max() < 5e-5
