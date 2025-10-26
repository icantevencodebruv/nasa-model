"""A/B comparison utilities with bootstrap CIs and paired tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy import stats

from abx.eval.types import EvalRunArtifacts


@dataclass
class MetricComparison:
    """Comparison statistics for a single metric."""

    metric: str
    base: float
    tuned: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int


@dataclass
class ComparisonSummary:
    """Grouped comparison results."""

    general: Dict[str, MetricComparison]
    niche: Dict[str, MetricComparison]


def compare_runs(
    base: EvalRunArtifacts,
    tuned: EvalRunArtifacts,
    seed: int = 42,
) -> ComparisonSummary:
    """Compute per-metric comparisons between base and tuned runs."""
    general_results = _compare_general(base, tuned, seed)
    niche_results = _compare_niche(base, tuned, seed)
    return ComparisonSummary(general=general_results, niche=niche_results)


def _compare_general(
    base: EvalRunArtifacts,
    tuned: EvalRunArtifacts,
    seed: int,
) -> Dict[str, MetricComparison]:
    comparisons: Dict[str, MetricComparison] = {}
    base_samples = {(s.task, s.id): s for s in base.general.samples}
    tuned_samples = {(s.task, s.id): s for s in tuned.general.samples}
    rng = np.random.default_rng(seed)

    for task_metric in base.general.task_metrics:
        task = task_metric.task
        aligned: List[Tuple] = []
        for (task_name, sample_id), base_sample in base_samples.items():
            if task_name != task:
                continue
            tuned_sample = tuned_samples.get((task, sample_id))
            if tuned_sample is None:
                continue
            aligned.append((base_sample, tuned_sample))
        if not aligned:
            continue
        base_scores = np.array([float(sample.correct) for sample, _ in aligned])
        tuned_scores = np.array([float(sample.correct) for _, sample in aligned])
        comparison = _build_comparison(
            metric=f"{task}_accuracy",
            base_value=base_scores.mean(),
            tuned_value=tuned_scores.mean(),
            base_scores=base_scores,
            tuned_scores=tuned_scores,
            rng=rng,
        )
        comparisons[task] = comparison
    return comparisons


def _compare_niche(
    base: EvalRunArtifacts,
    tuned: EvalRunArtifacts,
    seed: int,
) -> Dict[str, MetricComparison]:
    rng = np.random.default_rng(seed + 1)
    # Align by sample id
    base_samples = {sample.id: sample for sample in base.niche.samples}
    tuned_samples = {sample.id: sample for sample in tuned.niche.samples}
    aligned = [
        (base_samples[sid], tuned_samples[sid])
        for sid in base_samples
        if sid in tuned_samples
    ]
    if not aligned:
        return {}

    base_em = np.array([sample.em for sample, _ in aligned])
    tuned_em = np.array([sample.em for _, sample in aligned])
    em_comp = _build_comparison(
        metric="spaceqa_em",
        base_value=base_em.mean(),
        tuned_value=tuned_em.mean(),
        base_scores=base_em,
        tuned_scores=tuned_em,
        rng=rng,
    )

    base_f1 = np.array([sample.f1 for sample, _ in aligned])
    tuned_f1 = np.array([sample.f1 for _, sample in aligned])
    f1_comp = _build_comparison(
        metric="spaceqa_f1",
        base_value=base_f1.mean(),
        tuned_value=tuned_f1.mean(),
        base_scores=base_f1,
        tuned_scores=tuned_f1,
        rng=rng,
    )

    return {"em": em_comp, "f1": f1_comp}


def _build_comparison(
    metric: str,
    base_value: float,
    tuned_value: float,
    base_scores: np.ndarray,
    tuned_scores: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int = 500,
) -> MetricComparison:
    delta = tuned_value - base_value
    diffs = tuned_scores - base_scores
    if len(diffs) == 0:
        ci_low = ci_high = delta
        p_value = 1.0
    else:
        boot_means = _bootstrap_means(diffs, rng, n_bootstrap)
        ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
        _, p_value = stats.ttest_rel(tuned_scores, base_scores, alternative="two-sided")
    return MetricComparison(
        metric=metric,
        base=base_value,
        tuned=tuned_value,
        delta=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=float(p_value),
        n=len(diffs),
    )


def _bootstrap_means(
    diffs: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> np.ndarray:
    if len(diffs) == 0:
        return np.zeros(1)
    samples = rng.choice(diffs, size=(n_bootstrap, len(diffs)), replace=True)
    return samples.mean(axis=1)
