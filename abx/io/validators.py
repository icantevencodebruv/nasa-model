"""Lightweight dataset validators."""

from __future__ import annotations

from typing import Iterable, Set

from abx.io.datasets import NicheSample


def validate_niche_samples(samples: Iterable[NicheSample]) -> None:
    """Validate SpaceQA dataset constraints."""
    seen_ids: Set[str] = set()
    for sample in samples:
        if sample.id in seen_ids:
            raise ValueError(f"Duplicate sample id detected: {sample.id}")
        seen_ids.add(sample.id)
        if not sample.question.strip():
            raise ValueError(f"Empty question in sample {sample.id}")
        if not sample.answer.strip():
            raise ValueError(f"Empty answer in sample {sample.id}")
