"""Deterministic PDF-to-dataset pipeline stages."""

from __future__ import annotations

from .config import PipelineConfig, load_pipeline_config
from .pdf_pipeline import (
    chunk_fused_corpus,
    extract_ocr_channel,
    extract_native_channel,
    fuse_channels,
    ocr_sandwich_pdfs,
    PipelineError,
)
from .dataset_pipeline import audit_dataset, build_dataset
from .training import run_tiny_training

__all__ = [
    "PipelineConfig",
    "load_pipeline_config",
    "ocr_sandwich_pdfs",
    "extract_native_channel",
    "extract_ocr_channel",
    "fuse_channels",
    "chunk_fused_corpus",
    "build_dataset",
    "audit_dataset",
    "run_tiny_training",
    "PipelineError",
]
