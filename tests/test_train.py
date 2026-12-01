import pytest
import torch

from src import config
from src.config import Training, Variant
from src.data import load
from src.model import MultiExitModel, from_pretrained
from src.tokens import load_tokenizer, pad, pieces
from src.train import build, exit_weights, fine_tune, load_model, optimiser, per_exit_loss, run, save, train_heads
from tests.helpers import TINY, save_tiny_bert, twelve_layers

FAST = Training(learning_rate=1e-3, warmup=0.1, batch_size=8, epochs=30, weight_decay=0.01, max_grad_norm=1.0)
CPU = torch.device("cpu")


@pytest.fixture
def sample(sample_path, tokenizer_path):
    data = load(sample_path)
    rows = pieces(load_tokenizer(tokenizer_path, 64), data.train.texts)
    return data, rows


def tiny(exits=(1, 2, 3), seed=0):
    torch.manual_seed(seed)
    return MultiExitModel(TINY, 3, exits)


def test_deeper_exits_weigh_more_and_the_weights_add_up_to_one():
    weights = exit_weights((1, 2, 3, 6))
    torch.testing.assert_close(weights, torch.tensor([1, 2, 3, 6]) / 12)


def test_the_loss_at_each_exit_is_its_own_cross_entropy():
    logits = torch.randn(4, 2, 3)
    labels = torch.tensor([0, 2, 1, 1])
    expected = torch.stack([torch.nn.functional.cross_entropy(logits[:, e], labels) for e in range(2)])
    torch.testing.assert_close(per_exit_loss(logits, labels), expected)


def test_biases_and_norms_get_no_weight_decay_and_the_rate_warms_up_then_falls_to_zero():
    model = tiny()
    adam, schedule = optimiser(model.named_parameters(), FAST, steps=100)
    decayed, plain = adam.param_groups
    assert decayed["weight_decay"] == 0.01 and plain["weight_decay"] == 0.0
    names = {id(p): name for name, p in model.named_parameters()}
    assert all(names[id(p)].endswith("bias") or "norm" in names[id(p)] for p in plain["params"])
    rates = []
    for _ in range(100):
        rates.append(adam.param_groups[0]["lr"])
        adam.step()
        schedule.step()
    assert rates[0] == 0.0 and rates[10] == pytest.approx(1e-3) and rates[-1] < 2e-5
    assert max(rates) == pytest.approx(1e-3)


def test_fine_tuning_learns_the_sample(sample):
    data, rows = sample
    model = tiny().eval()
    ids, mask = pad(rows)
    labels = torch.tensor(data.train.labels)

    def accuracy():
        with torch.no_grad():
            return (model(ids, mask)[0][:, -1].argmax(-1) == labels).float().mean().item()

    before = accuracy()
    fine_tune(model, rows, data.train.labels, FAST, seed=0, device=CPU, report=lambda _: None)
    assert before < 0.5 and accuracy() > 0.9


def test_a_seed_alone_makes_building_and_fine_tuning_exactly_repeatable(sample, tiny_bert):
    data, rows = sample
    settings = Training(1e-3, 0.1, 8, 2, 0.01, 1.0)
    joint = Variant("joint", (1, 2, 3), "fine-tune", "test")
    runs = []
    for attempt, seed in enumerate((0, 0, 1)):
        torch.manual_seed(1234 + attempt)  # each attempt starts from a different state, so only build()'s reseeding can make them match
        model = build(joint, data.intents, seed, tiny_bert[1], TINY)
        fine_tune(model, rows, data.train.labels, settings, seed=seed, device=CPU, report=lambda _: None)
        runs.append(model.state_dict())
    assert all(torch.equal(runs[0][k], runs[1][k]) for k in runs[0])
    assert not all(torch.equal(runs[0][k], runs[2][k]) for k in runs[0])


def test_training_added_exits_teaches_them_and_leaves_the_frozen_model_untouched(sample, tiny_bert):
    data, rows = sample
    model = from_pretrained(tiny_bert[1], 3, (1, 2, 3), TINY)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ids, mask = pad(rows)
    labels = torch.tensor(data.train.labels)

    def accuracy(exit):
        with torch.no_grad():
            return (model.eval()(ids, mask)[0][:, exit].argmax(-1) == labels).float().mean().item()

    chance = [accuracy(e) for e in (0, 1)]
    # A random encoder's vectors differ little between requests, so the exits need a strong push.
    strong = Training(learning_rate=1e-2, warmup=0.1, batch_size=8, epochs=100, weight_decay=0.01, max_grad_norm=1.0)
    train_heads(model, rows, data.train.labels, strong, seed=0, device=CPU, report=lambda _: None)
    after = model.state_dict()
    for name in before:
        frozen = name.startswith("encoder.") or name.startswith("exits.2.")
        assert torch.equal(before[name], after[name]) == frozen, name
    assert all(p.requires_grad for p in model.parameters())
    assert all(accuracy(e) > max(0.6, start) for e, start in zip((0, 1), chance))


def test_a_saved_model_gives_the_same_answers_after_loading(tmp_path):
    model = tiny().eval()
    path = tmp_path / "model.pt"
    save(model, config.VARIANTS["joint"], 0, ["a", "b", "c"], 1.0, path)
    loaded, saved = load_model(path)
    ids = torch.tensor([[2, 10, 11, 3]])
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids)[0], model(ids)[0])
    assert saved["exits"] == [1, 2, 3] and saved["intents"] == ["a", "b", "c"] and saved["bert_revision"] == config.BERT_REVISION


def test_exits_added_to_the_full_model_start_from_its_trained_weights(tmp_path, monkeypatch, tiny_bert):
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path)
    full = tiny(exits=(3,), seed=5).eval()
    save(full, config.VARIANTS["full"], 0, ["a", "b", "c"], 1.0, tmp_path / "full" / "seed_0.pt")
    heads = Variant("two_stage", (1, 2, 3), "heads", "test")
    model = build(heads, ["a", "b", "c"], 0, tiny_bert[1], TINY)
    assert all(torch.equal(a, b) for a, b in zip(model.encoder.state_dict().values(), full.encoder.state_dict().values()))
    assert all(torch.equal(a, b) for a, b in zip(model.exits[-1].state_dict().values(), full.exits[0].state_dict().values()))
    with pytest.raises(ValueError, match="not the full model"):
        build(heads, ["a", "b", "other"], 0, tiny_bert[1], TINY)


def test_the_full_model_trains_first_with_its_own_settings_and_retraining_it_makes_the_two_stage_model_stale(sample_path, tokenizer_path, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path)
    monkeypatch.setattr(config, "FINE_TUNE", Training(1e-3, 0.1, 32, 1, 0.01, 1.0))
    monkeypatch.setattr(config, "HEADS", Training(1e-3, 0.1, 32, 2, 0.01, 1.0))
    data, tokenizer = load(sample_path), load_tokenizer(tokenizer_path, 64)
    shape = twelve_layers()
    _, weights = save_tiny_bert(tmp_path, shape)
    lines = []
    run(["two_stage", "full"], [0], data, tokenizer, weights, shape, CPU, report=lines.append)
    started = [line for line in lines if line.startswith(("full,", "two_stage,"))]
    assert started[0].startswith("full, seed 0:") and started[1].startswith("two_stage, seed 0:")
    epochs = [line.split(":")[0].strip() for line in lines if line.strip().startswith("epoch")]
    assert epochs == ["epoch 1", "epoch 1", "epoch 2"]  # one epoch of fine-tuning, then two for the added exits
    lines.clear()
    run(["full", "two_stage"], [0], data, tokenizer, weights, shape, CPU, report=lines.append)
    assert "full, seed 0: already trained" in lines and "two_stage, seed 0: already trained" in lines
    lines.clear()
    run(["full"], [0], data, tokenizer, weights, shape, CPU, force=True, report=lambda _: None)
    run(["full", "two_stage"], [0], data, tokenizer, weights, shape, CPU, report=lines.append)
    assert "full, seed 0: already trained" in lines and not any(line == "two_stage, seed 0: already trained" for line in lines)


def test_a_two_stage_model_without_its_full_model_is_refused(sample_path, tokenizer_path, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path)
    shape = twelve_layers()
    _, weights = save_tiny_bert(tmp_path, shape)
    with pytest.raises(FileNotFoundError, match="train it first"):
        run(["two_stage"], [0], load(sample_path), load_tokenizer(tokenizer_path, 64), weights, shape, CPU, report=lambda _: None)
