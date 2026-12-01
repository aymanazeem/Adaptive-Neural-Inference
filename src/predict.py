"""Run every trained model over the validation, test and typo requests, and save what each exit says.

Saving every exit's logits and out-of-scope scores lets the evaluation try any exit rule offline,
without running the models again. The timing benchmark runs the real models separately.
"""

import argparse

import numpy as np
import torch

from src import config
from src.data import Dataset, Split, check_counts, load
from src.download import fetch
from src.model import MultiExitModel
from src.noise import add_typos
from src.ood import fit_gaussians, mahalanobis
from src.runtime import best_device
from src.tokens import load_tokenizer, pad, pieces
from src.train import checkpoint_path, load_model


def outputs_path(variant: str, seed: int):
    return config.CHECKPOINTS_DIR / variant / f"seed_{seed}.npz"


def gaussians_path(variant: str, seed: int):
    return config.CHECKPOINTS_DIR / variant / f"seed_{seed}.gaussians.pt"


@torch.no_grad()
def exit_outputs(model: MultiExitModel, rows, device, batch_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Every exit's logits (rows, exits, classes) and [CLS] vectors (rows, exits, hidden), on the CPU,
    in the rows' order. Rows run in order of length so that batches carry little padding."""
    model.to(device).eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    logits = torch.empty(len(rows), len(model.exit_layers), model.exits[0].out.out_features)
    cls = torch.empty(len(rows), len(model.exit_layers), model.encoder.config.hidden)
    for start in range(0, len(rows), batch_size):
        chosen = order[start : start + batch_size]
        ids, mask = pad([rows[i] for i in chosen])
        batch_logits, batch_cls = model(ids.to(device), mask.to(device))
        logits[chosen] = batch_logits.float().cpu()
        cls[chosen] = batch_cls.float().cpu()
    return logits, cls


def evaluation_sets(data: Dataset) -> dict[str, Split]:
    """Validation, test, and the test requests again with typing slips at each rate."""
    sets = {"val": data.val, "test": data.test}
    for rate in config.TYPO_RATES:
        texts = tuple(add_typos(text, rate, config.TYPO_SEED) for text in data.test.texts)
        sets[f"typos_{rate}"] = Split(texts, data.test.labels)
    return sets


def predict(model: MultiExitModel, data: Dataset, tokenizer, device) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor]]:
    """Each exit's logits and Mahalanobis distances on every evaluation set, and the fitted Gaussians.

    The Gaussians are fitted to the training requests' [CLS] vectors at each exit, never to
    validation or test requests."""
    _, train_cls = exit_outputs(model, pieces(tokenizer, data.train.texts), device)
    train_labels = torch.tensor(data.train.labels)
    gaussians = [fit_gaussians(train_cls[:, e], train_labels) for e in range(train_cls.shape[1])]
    outputs = {"exits": np.array(model.exit_layers)}
    for name, split in evaluation_sets(data).items():
        rows = pieces(tokenizer, split.texts)
        logits, cls = exit_outputs(model, rows, device)
        outputs[f"{name}_logits"] = logits.numpy()
        outputs[f"{name}_mahalanobis"] = torch.stack([mahalanobis(cls[:, e], g) for e, g in enumerate(gaussians)], dim=1).numpy()
        outputs[f"{name}_labels"] = np.array(split.labels)
        outputs[f"{name}_pieces"] = np.array([len(row) for row in rows])
    fitted = {"means": torch.stack([g.means for g in gaussians]), "whiten": torch.stack([g.whiten for g in gaussians])}
    return outputs, fitted


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Save every exit's outputs for each trained model.")
    parser.add_argument("--variants", nargs="+", default=list(config.VARIANTS), choices=list(config.VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    parser.add_argument("--force", action="store_true", help="predict again even if outputs exist")
    args = parser.parse_args(argv)

    data = load(fetch(config.CLINC_FULL))
    check_counts(data)
    tokenizer = load_tokenizer(fetch(config.BERT_FILES["tokenizer.json"]), config.MAX_PIECES)
    device = best_device()
    for seed in args.seeds:
        for name in args.variants:
            out = outputs_path(name, seed)
            if out.exists() and not args.force:
                continue
            model, _ = load_model(checkpoint_path(name, seed))
            outputs, fitted = predict(model, data, tokenizer, device)
            torch.save(fitted, gaussians_path(name, seed))
            partial = out.with_name(out.stem + ".part.npz")
            np.savez(partial, **outputs)
            partial.replace(out)
            print(f"{name}, seed {seed}: outputs saved")


if __name__ == "__main__":
    main()
