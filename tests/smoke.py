"""The whole pipeline at toy scale on the CPU, in a throwaway folder: a tiny random BERT as deep as
BERT-base, the sample's requests and a tokeniser built from them. It shows that every stage runs and
hands the next stage what it needs, in under a minute. It says nothing about the real results.

Run it with `make smoke`; the tests run it too.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch

from src import config, predict, train
from src.data import load
from src.tokens import load_tokenizer
from tests.helpers import SAMPLE, build_tokenizer, save_tiny_bert, twelve_layers

CPU = torch.device("cpu")


def run_smoke(folder: Path, report=print) -> None:
    shape = twelve_layers()
    data = load(SAMPLE)
    tokenizer = load_tokenizer(build_tokenizer(folder), config.MAX_PIECES)
    _, weights = save_tiny_bert(folder, shape)
    names, seeds = list(config.VARIANTS), [0]
    kept = config.CHECKPOINTS_DIR
    config.CHECKPOINTS_DIR = folder / "checkpoints"
    try:
        train.run(names, seeds, data, tokenizer, weights, shape, CPU, report=report)
        predict.run(names, seeds, data, tokenizer, CPU, report=report)
        for name in names:
            assert train.checkpoint_path(name, 0).exists() and predict.outputs_path(name, 0).exists(), name
        again = []
        train.run(names, seeds, data, tokenizer, weights, shape, CPU, report=again.append)
        predict.run(names, seeds, data, tokenizer, CPU, report=again.append)
        assert all("already" in line for line in again[1:]), again
        full, two_stage = (np.load(predict.outputs_path(name, 0))["test_logits"] for name in ("full", "two_stage"))
        assert np.array_equal(two_stage[:, -1], full[:, 0]), "the two-stage model's last exit is the full model"
    finally:
        config.CHECKPOINTS_DIR = kept
    report("Smoke run passed: every model trained, every exit's outputs saved, and a second run redid nothing.")


def main() -> None:
    config.CHECKPOINTS_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="smoke-", dir=config.CHECKPOINTS_DIR) as folder:
        run_smoke(Path(folder))


if __name__ == "__main__":
    main()
