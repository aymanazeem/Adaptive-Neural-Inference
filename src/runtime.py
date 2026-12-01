"""Where the code runs, and the seeds that make a run repeatable."""

import random

import torch


def best_device() -> torch.device:
    """Apple's GPU through PyTorch's MPS backend when there is one, otherwise the CPU."""
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed Python's and PyTorch's generators, which also seeds Apple's GPU. Even so, some GPU
    operations are not exactly repeatable, so results are compared across several seeds."""
    random.seed(seed)
    torch.manual_seed(seed)
