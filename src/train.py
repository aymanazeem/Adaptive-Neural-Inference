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
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from src import config
from src.config import Training, Variant
from src.data import check_counts, load
from src.download import fetch
from src.encoder import EncoderConfig
from src.model import MultiExitModel, from_pretrained
from src.runtime import best_device, seed_everything
from src.tokens import load_tokenizer, pad, pieces


def exit_weights(exits: tuple[int, ...]) -> torch.Tensor:
    """Each exit's share of the loss, in proportion to its depth, so the deeper exits, which have the
    most to gain from the layers below them, count most. The shares add up to 1."""
    weights = torch.tensor(exits, dtype=torch.float)
    return weights / weights.sum()


def per_exit_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The mean cross-entropy at each exit, from logits of shape (batch, exits, classes)."""
    targets = labels[:, None].expand(-1, logits.shape[1])
    return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none").mean(dim=0)


def optimiser(named_parameters, settings: Training, steps: int):
    """AdamW with a linear warm-up and decay. As in BERT, biases and LayerNorm weights get no weight decay."""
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


@torch.no_grad()
def cls_vectors(model: MultiExitModel, rows, device, batch_size: int = 256) -> torch.Tensor:
    """The [CLS] vector at every exit for each row, shape (rows, exits, hidden), in the rows' order."""
    model.to(device).eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    out = torch.empty(len(rows), len(model.exit_layers), model.encoder.config.hidden, device=device)
    for start in range(0, len(rows), batch_size):
        chosen = order[start : start + batch_size]
        ids, mask = pad([rows[i] for i in chosen])
        out[chosen] = model(ids.to(device), mask.to(device))[1]
    return out


def train_heads(model: MultiExitModel, rows, labels, settings: Training, seed: int, device, report=print) -> None:
    """Train only the exits before the last, on [CLS] vectors from the frozen encoder. The encoder
    and the last exit stay exactly as the full model left them."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    heads = model.exits[:-1]
    for parameter in heads.parameters():
        parameter.requires_grad_(True)
    features = cls_vectors(model, rows, device)[:, :-1]
    labels = torch.tensor(labels, device=device)
    adam, schedule = optimiser(heads.named_parameters(), settings, settings.epochs * math.ceil(len(rows) / settings.batch_size))
    order = torch.Generator().manual_seed(seed)
    heads.train()
    for epoch in range(1, settings.epochs + 1):
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(rows), generator=order).split(settings.batch_size):
            batch = batch.to(device)
            logits = torch.stack([head(features[batch, i]) for i, head in enumerate(heads)], dim=1)
            loss = per_exit_loss(logits, labels[batch]).sum()
            adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(heads.parameters(), settings.max_grad_norm)
            adam.step()
            schedule.step()
            total += loss.detach() * len(batch)
        report(f"  epoch {epoch}: mean training loss over the added exits {total.item() / len(rows):.4f}")
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.eval()


def checkpoint_path(variant: str, seed: int) -> Path:
    return config.CHECKPOINTS_DIR / variant / f"seed_{seed}.pt"


def save(model: MultiExitModel, variant: Variant, seed: int, intents, seconds: float, path: Path) -> None:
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
    }
    partial = path.with_name(path.name + ".part")
    torch.save(saved, partial)
    partial.replace(path)


def load_model(path: Path) -> tuple[MultiExitModel, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = MultiExitModel(EncoderConfig(**saved["encoder"]), len(saved["intents"]), tuple(saved["exits"]))
    model.load_state_dict(saved["state"])
    return model.eval(), saved


def build(variant: Variant, classes: int, seed: int, weights: Path, encoder: EncoderConfig) -> MultiExitModel:
    """A model on BERT's weights, or for "heads" the full model of the same seed with exits added."""
    seed_everything(seed)
    model = from_pretrained(weights, classes, variant.exits, encoder)
    if variant.stage == "heads":
        full, _ = load_model(checkpoint_path("full", seed))
        model.encoder.load_state_dict(full.encoder.state_dict())
        model.exits[-1].load_state_dict(full.exits[-1].state_dict())
    return model


def train(variant: Variant, seed: int, rows, labels, intents, weights: Path, encoder: EncoderConfig = EncoderConfig(), device=None) -> Path:
    device = device or best_device()
    started = time.perf_counter()
    model = build(variant, len(intents), seed, weights, encoder)
    if variant.stage == "heads":
        train_heads(model, rows, labels, config.HEADS, seed, device)
    else:
        fine_tune(model, rows, labels, config.FINE_TUNE, seed, device)
    path = checkpoint_path(variant.name, seed)
    save(model, variant, seed, intents, time.perf_counter() - started, path)
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune every model variant with every seed.")
    parser.add_argument("--variants", nargs="+", default=list(config.VARIANTS), choices=list(config.VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    parser.add_argument("--force", action="store_true", help="train again even if a checkpoint exists")
    args = parser.parse_args(argv)

    data = load(fetch(config.CLINC_FULL))
    check_counts(data)
    tokenizer = load_tokenizer(fetch(config.BERT_FILES["tokenizer.json"]), config.MAX_PIECES)
    weights = fetch(config.BERT_FILES["model.safetensors"])
    rows = pieces(tokenizer, data.train.texts)
    device = best_device()
    print(f"Training on {device.type}, with {len(rows):,} training requests")
    for seed in args.seeds:
        for name in args.variants:
            variant = config.VARIANTS[name]
            path = checkpoint_path(name, seed)
            if path.exists() and not args.force:
                print(f"{name}, seed {seed}: already trained")
                continue
            print(f"{name}, seed {seed}: {variant.description}")
            started = time.perf_counter()
            train(variant, seed, rows, data.train.labels, data.intents, weights, device=device)
            print(f"  done in {(time.perf_counter() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
