"""Fine-tune the models: the full model, the two multi-exit models and the shallow models.

Fine-tuning starts from BERT's published weights and adjusts them to classify CLINC150's intents.
The loss is cross-entropy: minus the log of the probability the model gives to the right intent,
averaged over a batch of requests. A model with several exits adds up one such loss per exit.
Every model trains for a fixed number of epochs (passes over the training data) and keeps its final
weights, so no choice depends on the validation or test requests.
"""

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from src import config
from src.config import Training, Variant
from src.data import Dataset, check_counts, load
from src.download import fetch, sha256_of
from src.encoder import EncoderConfig
from src.model import MultiExitModel, batched_forward, from_pretrained
from src.runtime import best_device, seed_everything
from src.tokens import load_tokenizer, pad, pieces


def exit_weights(exits: tuple[int, ...]) -> torch.Tensor:
    """Each exit's share of the loss, in proportion to its depth, as in PABEE (its equation 6). The
    shares add up to 1."""
    weights = torch.tensor(exits, dtype=torch.float)
    return weights / weights.sum()


def per_exit_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The mean cross-entropy at each exit, from logits of shape (batch, exits, classes)."""
    targets = labels[:, None].expand(-1, logits.shape[1])
    return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none").mean(dim=0)


def optimiser(named_parameters, settings: Training, steps: int):
    """AdamW with a linear warm-up and decay. As in BERT's training code (optimization.py), biases and
    LayerNorm weights get no weight decay."""
    trainable = [(name, p) for name, p in named_parameters if p.requires_grad]
    plain = [p for name, p in trainable if name.endswith("bias") or "norm" in name]
    decayed = [p for name, p in trainable if not (name.endswith("bias") or "norm" in name)]
    adam = torch.optim.AdamW(
        [{"params": decayed, "weight_decay": settings.weight_decay}, {"params": plain, "weight_decay": 0.0}],
        lr=settings.learning_rate,
    )
    warmup = round(settings.warmup * steps)

    def scale(step: int) -> float:
        return step / max(1, warmup) if step < warmup else max(0.0, (steps - step) / max(1, steps - warmup))

    return adam, torch.optim.lr_scheduler.LambdaLR(adam, scale)


def fine_tune(model: MultiExitModel, rows, labels, settings: Training, seed: int, device, report=print) -> None:
    """Train every weight of `model` on word-piece rows and their intent labels."""
    model.to(device).train()
    weights = exit_weights(model.exit_layers).to(device)
    labels = torch.tensor(labels)
    adam, schedule = optimiser(model.named_parameters(), settings, settings.epochs * math.ceil(len(rows) / settings.batch_size))
    order = torch.Generator().manual_seed(seed)
    for epoch in range(1, settings.epochs + 1):
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(rows), generator=order).split(settings.batch_size):
            ids, mask = pad([rows[i] for i in batch])
            logits, _ = model(ids.to(device), mask.to(device))
            loss = per_exit_loss(logits, labels[batch].to(device)) @ weights
            adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
            adam.step()
            schedule.step()
            total += loss.detach() * len(batch)
        report(f"  epoch {epoch}: mean training loss {total.item() / len(rows):.4f}")
    model.eval()


def train_heads(model: MultiExitModel, rows, labels, settings: Training, seed: int, device, report=print) -> None:
    """Train only the exits before the last, on [CLS] vectors from the frozen encoder, computed once
    with dropout off, as the exits will see them when answering. The encoder and the last exit stay
    exactly as the full model left them."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    heads = model.exits[:-1]
    for parameter in heads.parameters():
        parameter.requires_grad_(True)
    features = batched_forward(model, rows, device)[1][:, :-1].to(device)
    labels = torch.tensor(labels, device=device)
    adam, schedule = optimiser(heads.named_parameters(), settings, settings.epochs * math.ceil(len(rows) / settings.batch_size))
    order = torch.Generator().manual_seed(seed)
    heads.train()
    for epoch in range(1, settings.epochs + 1):
        total = torch.zeros(len(heads), device=device)
        for batch in torch.randperm(len(rows), generator=order).split(settings.batch_size):
            batch = batch.to(device)
            logits = torch.stack([head(features[batch, i]) for i, head in enumerate(heads)], dim=1)
            losses = per_exit_loss(logits, labels[batch])
            adam.zero_grad(set_to_none=True)
            losses.sum().backward()
            torch.nn.utils.clip_grad_norm_(heads.parameters(), settings.max_grad_norm)
            adam.step()
            schedule.step()
            total += losses.detach() * len(batch)
        by_exit = " ".join(f"{loss:.2f}" for loss in (total / len(rows)).tolist())
        report(f"  epoch {epoch}: mean training loss at exits 1 to {len(heads)}: {by_exit}")
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.eval()


def checkpoint_path(variant: str, seed: int) -> Path:
    return config.CHECKPOINTS_DIR / variant / f"seed_{seed}.pt"


def save(model: MultiExitModel, variant: Variant, seed: int, intents, seconds: float, path: Path, source: str | None = None) -> None:
    """Write a checkpoint atomically. `source` is the SHA-256 of the full model's checkpoint that a
    two-stage model was built on, so that a retrained full model makes it stale."""
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {
        "state": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
        "encoder": asdict(model.encoder.config),
        "exits": list(model.exit_layers),
        "intents": list(intents),
        "variant": variant.name,
        "seed": seed,
        "bert_revision": config.BERT_REVISION,
        "train_seconds": seconds,
        "source_sha256": source,
    }
    partial = path.with_name(path.name + ".part")
    torch.save(saved, partial)
    partial.replace(path)


def load_model(path: Path) -> tuple[MultiExitModel, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = MultiExitModel(EncoderConfig(**saved["encoder"]), len(saved["intents"]), tuple(saved["exits"]))
    model.load_state_dict(saved["state"])
    return model.eval(), saved


def build(variant: Variant, intents, seed: int, weights: Path, encoder: EncoderConfig) -> MultiExitModel:
    """A model on BERT's weights, or for "heads" the full model of the same seed with exits added."""
    seed_everything(seed)
    model = from_pretrained(weights, len(intents), variant.exits, encoder)
    if variant.stage == "heads":
        full, saved = load_model(checkpoint_path("full", seed))
        expected = {"variant": "full", "seed": seed, "intents": list(intents), "bert_revision": config.BERT_REVISION}
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{checkpoint_path('full', seed)} is not the full model of seed {seed} for these intents")
        model.encoder.load_state_dict(full.encoder.state_dict())
        model.exits[-1].load_state_dict(full.exits[-1].state_dict())
    return model


def train(variant: Variant, seed: int, rows, labels, intents, weights: Path, encoder: EncoderConfig = EncoderConfig(), device=None, report=print) -> Path:
    device = device or best_device()
    started = time.perf_counter()
    model = build(variant, intents, seed, weights, encoder)
    source = None
    if variant.stage == "heads":
        source = sha256_of(checkpoint_path("full", seed))
        train_heads(model, rows, labels, config.HEADS, seed, device, report)
    else:
        fine_tune(model, rows, labels, config.FINE_TUNE, seed, device, report)
    path = checkpoint_path(variant.name, seed)
    save(model, variant, seed, intents, time.perf_counter() - started, path, source)
    return path


def up_to_date(variant: Variant, seed: int) -> bool:
    """Whether a checkpoint exists and, for a two-stage model, was built on the current full model."""
    path = checkpoint_path(variant.name, seed)
    if not path.exists():
        return False
    if variant.stage != "heads":
        return True
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint_path("full", seed).exists() and saved.get("source_sha256") == sha256_of(checkpoint_path("full", seed))


def run(names, seeds, data: Dataset, tokenizer, weights: Path, encoder: EncoderConfig = EncoderConfig(), device=None, force: bool = False, report=print) -> None:
    """Train the named variants with the given seeds, in the order of `config.VARIANTS`, so that a
    full model is always trained before the two-stage model built on it. Up-to-date checkpoints are
    kept unless `force` is set."""
    device = device or best_device()
    rows = pieces(tokenizer, data.train.texts)
    report(f"Training on {device.type}, with {len(rows):,} training requests")
    for seed in seeds:
        for name in [name for name in config.VARIANTS if name in names]:
            variant = config.VARIANTS[name]
            if not force and up_to_date(variant, seed):
                report(f"{name}, seed {seed}: already trained")
                continue
            if variant.stage == "heads" and not checkpoint_path("full", seed).exists():
                raise FileNotFoundError(f"{name}, seed {seed} needs the full model of seed {seed}: train it first")
            report(f"{name}, seed {seed}: {variant.description}")
            started = time.perf_counter()
            train(variant, seed, rows, data.train.labels, data.intents, weights, encoder, device, report)
            report(f"  done in {(time.perf_counter() - started) / 60:.1f} minutes")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune every model variant with every seed.")
    parser.add_argument("--variants", nargs="+", default=list(config.VARIANTS), choices=list(config.VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    parser.add_argument("--force", action="store_true", help="train again even if an up-to-date checkpoint exists")
    args = parser.parse_args(argv)
    data = load(fetch(config.CLINC_FULL))
    check_counts(data)
    tokenizer = load_tokenizer(fetch(config.BERT_FILES["tokenizer.json"]), config.MAX_PIECES)
    run(args.variants, args.seeds, data, tokenizer, fetch(config.BERT_FILES["model.safetensors"]), force=args.force)


if __name__ == "__main__":
    main()
