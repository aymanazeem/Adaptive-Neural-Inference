"""The whole pipeline at toy scale on the CPU, in a throwaway folder: a tiny random BERT as deep as
BERT-base, the sample's requests and a tokeniser built from them. It shows that every stage runs and
hands the next stage what it needs, in under a minute. It says nothing about the real results.

Run it with `make smoke`; the tests run it too.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch

from src import benchmark, charts, config, evaluate, predict, train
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
    kept = config.CHECKPOINTS_DIR, config.RESULTS_DIR, config.BENCHMARK_REQUESTS, config.BENCHMARK_ROUNDS, config.BENCHMARK_WARMUP, config.BENCHMARK_IDLE_SECONDS
    config.CHECKPOINTS_DIR, config.RESULTS_DIR = folder / "checkpoints", folder / "results"
    config.BENCHMARK_REQUESTS, config.BENCHMARK_ROUNDS, config.BENCHMARK_WARMUP, config.BENCHMARK_IDLE_SECONDS = 6, 1, 1, 1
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
        settings, summary, runs = evaluate.evaluate_all(data, report=report)
        evaluate.write(settings, summary, runs, report=report)
        assert set(summary) == set(names) and (config.RESULTS_DIR / "evaluation.json").exists()
        # A toy run's numbers mean nothing, so the claims behind the real charts' titles aren't checked.
        charts.draw_all(summary, folder / "charts", check=False, report=lambda _: None)
        assert all((folder / "charts" / f"{name}.png").exists() for name in charts.CHARTS)
        threads = torch.get_num_threads()
        # A toy run's timings mean nothing either, so a busy machine or battery power doesn't stop it.
        timed = benchmark.benchmark(data, tokenizer, seeds, ["cpu"], anyway=True, report=lambda _: None)
        torch.set_num_threads(threads)
        assert all(entry["cpu"]["summary"]["lowest_agreement_with_evaluation"] == 1.0 for entry in timed["systems"].values())
    finally:
        config.CHECKPOINTS_DIR, config.RESULTS_DIR, config.BENCHMARK_REQUESTS, config.BENCHMARK_ROUNDS, config.BENCHMARK_WARMUP, config.BENCHMARK_IDLE_SECONDS = kept
    report("Smoke run passed: every model trained, saved its outputs, was evaluated, charted and timed, and a second run redid nothing.")


def main() -> None:
    config.CHECKPOINTS_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="smoke-", dir=config.CHECKPOINTS_DIR) as folder:
        run_smoke(Path(folder))


if __name__ == "__main__":
    main()
