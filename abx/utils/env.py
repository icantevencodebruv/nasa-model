"""Environment and device utilities with Mac-first safeguards."""

from __future__ import annotations

import logging

import torch


LOG = logging.getLogger(__name__)


def ensure_mps_available() -> torch.device:
    """Ensure that Metal Performance Shaders (MPS) is available."""
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS backend is required but not available. "
            "Ensure you are running on macOS 13+ with an Apple Silicon GPU "
            "and that PyTorch was installed with MPS support."
        )
    LOG.info("Using Apple MPS backend for accelerated operations.")
    return torch.device("mps")


def default_device() -> torch.device:
    """Return the default torch.device with Mac-first preference."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    LOG.warning("MPS not available; falling back to CPU. Performance may be degraded.")
    return torch.device("cpu")
