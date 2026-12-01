"""Run every trained model over the validation, test and typo requests, and save what each exit says.

Saving every exit's logits and out-of-scope scores lets the evaluation try any exit rule offline,
without running the models again. The timing benchmark runs the real models separately.
"""

import argparse

import numpy as np
import torch

from src import config
from src.data import Dataset, Split, check_counts, load
from src.download import fetch, sha256_of
from src.model import MultiExitModel, batched_forward
from src.noise import add_typos
from src.ood import fit_gaussians, mahalanobis
from src.runtime import best_device
from src.tokens import load_tokenizer, pieces
from src.train import checkpoint_path, load_model


def outputs_path(variant: str, seed: int):
    return config.CHECKPOINTS_DIR / variant / f"seed_{seed}.npz"


def gaussians_path(variant: str, seed: int):
    return config.CHECKPOINTS_DIR / variant / f"seed_{seed}.gaussians.pt"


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
    _, train_cls = batched_forward(model, pieces(tokenizer, data.train.texts), device)
    train_labels = torch.tensor(data.train.labels)
    gaussians = [fit_gaussians(train_cls[:, e], train_labels) for e in range(train_cls.shape[1])]
    outputs = {"exits": np.array(model.exit_layers)}
    for name, split in evaluation_sets(data).items():
        rows = pieces(tokenizer, split.texts)
        logits, cls = batched_forward(model, rows, device)
        outputs[f"{name}_logits"] = logits.numpy()
        outputs[f"{name}_mahalanobis"] = torch.stack([mahalanobis(cls[:, e], g) for e, g in enumerate(gaussians)], dim=1).numpy()
        outputs[f"{name}_labels"] = np.array(split.labels)
        outputs[f"{name}_pieces"] = np.array([len(row) for row in rows])
    fitted = {"means": torch.stack([g.means for g in gaussians]), "whiten": torch.stack([g.whiten for g in gaussians])}
    return outputs, fitted


def up_to_date(variant: str, seed: int, source: str) -> bool:
    """Whether saved outputs exist and came from the checkpoint with fingerprint `source`."""
    path = outputs_path(variant, seed)
    if not path.exists() or not gaussians_path(variant, seed).exists():
        return False
    with np.load(path) as saved:
        return "checkpoint_sha256" in saved and str(saved["checkpoint_sha256"]) == source


def run(names, seeds, data: Dataset, tokenizer, device=None, force: bool = False, report=print) -> None:
    """Save the outputs of every trained model named, unless up-to-date outputs exist."""
    device = device or best_device()
    for seed in seeds:
        for name in [name for name in config.VARIANTS if name in names]:
            checkpoint = checkpoint_path(name, seed)
            if not checkpoint.exists():
                report(f"{name}, seed {seed}: not trained yet, skipped")
                continue
            source = sha256_of(checkpoint)
            if not force and up_to_date(name, seed, source):
                report(f"{name}, seed {seed}: outputs already saved")
                continue
            model, _ = load_model(checkpoint)
            outputs, fitted = predict(model, data, tokenizer, device)
            outputs["checkpoint_sha256"] = np.array(source)
            gaussians = gaussians_path(name, seed)
            partial = gaussians.with_name(gaussians.name + ".part")
            torch.save(fitted, partial)
            partial.replace(gaussians)
            out = outputs_path(name, seed)
            partial = out.with_name(out.stem + ".part.npz")
            np.savez(partial, **outputs)
            partial.replace(out)
            report(f"{name}, seed {seed}: outputs saved")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Save every exit's outputs for each trained model.")
    parser.add_argument("--variants", nargs="+", default=list(config.VARIANTS), choices=list(config.VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    parser.add_argument("--force", action="store_true", help="predict again even if up-to-date outputs exist")
    args = parser.parse_args(argv)
    data = load(fetch(config.CLINC_FULL))
    check_counts(data)
    tokenizer = load_tokenizer(fetch(config.BERT_FILES["tokenizer.json"]), config.MAX_PIECES)
    run(args.variants, args.seeds, data, tokenizer, force=args.force)


if __name__ == "__main__":
    main()
