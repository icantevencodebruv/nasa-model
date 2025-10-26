"""Matplotlib figure helpers for reports."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np

from abx.eval.compare import ComparisonSummary, MetricComparison
from abx.eval.types import GeneralTaskMetrics, NicheAggregateMetrics


def plot_general_accuracy(metrics: Sequence[GeneralTaskMetrics], output_path: Path) -> None:
    tasks = [metric.task for metric in metrics]
    values = [metric.accuracy for metric in metrics]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(tasks, values, color="#1f77b4")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("General Benchmark Accuracy")
    ax.bar_label(bars, fmt="%.2f")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_spaceqa_metrics(metrics: NicheAggregateMetrics, output_path: Path) -> None:
    labels = ["EM", "F1"]
    values = [metrics.em, metrics.f1]
    fig, ax = plt.subplots(figsize=(4, 4))
    bars = ax.bar(labels, values, color="#2ca02c")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("SpaceQA Metrics")
    ax.bar_label(bars, fmt="%.2f")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_comparison_deltas(comparisons: Iterable[MetricComparison], output_path: Path) -> None:
    metrics = list(comparisons)
    if not metrics:
        return
    labels = [comp.metric for comp in metrics]
    deltas = [comp.delta for comp in metrics]
    ci_low = [comp.delta - comp.ci_low for comp in metrics]
    ci_high = [comp.ci_high - comp.delta for comp in metrics]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x, deltas, yerr=[ci_low, ci_high], align="center", alpha=0.7, ecolor="black", capsize=6, color="#ff7f0e")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Delta (Tuned - Base)")
    ax.set_title("Metric Deltas with 95% CI")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
