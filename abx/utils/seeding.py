"""Global seeding helpers for reproducibility."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class SeedConfig:
    """Bundle of seeds used across the project."""

    project_seed: int
    dataloader_seed: int | None = None
    eval_seed: int | None = None


def set_global_seeds(seed: int) -> SeedConfig:
    """Set seeds for Python, NumPy, and PyTorch (CPU + MPS)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    return SeedConfig(project_seed=seed, dataloader_seed=seed, eval_seed=seed)


def seed_worker(worker_id: int, base_seed: int) -> None:
    """Worker seeding compatible with PyTorch data loaders."""
    seed = base_seed + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_indices(total: int, max_samples: int, seed: int) -> Iterable[int]:
    """Sample deterministic subset of indices."""
    rng = np.random.default_rng(seed)
    if total <= max_samples:
        return range(total)
    return rng.choice(total, size=max_samples, replace=False, shuffle=False)
