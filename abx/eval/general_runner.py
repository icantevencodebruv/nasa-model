"""General benchmark evaluation pipeline."""

from __future__ import annotations

import logging
from statistics import mean
from typing import Dict, List, Mapping, Sequence

from abx.config.schema import EvalDecodeParams
from abx.eval.types import GeneralEvalResult, GeneralSampleResult, GeneralTaskMetrics
from abx.io.datasets import GeneralSample, load_general_samples
from abx.models.interfaces import GenerationConfig, ModelInterface
from abx.utils.cost import TokenUsage


LOG = logging.getLogger(__name__)

CHOICE_LABELS = ["A", "B", "C", "D", "E"]


def evaluate_general_tasks(
    model: ModelInterface,
    tasks: Sequence[str],
    decode_params: EvalDecodeParams,
    seed: int,
    dataset_cfg: Mapping[str, Mapping[str, object]] | None = None,
) -> GeneralEvalResult:
    """Evaluate multiple-choice benchmarks."""
    generation_config = GenerationConfig(
        temperature=decode_params.temperature,
        top_p=decode_params.top_p,
        max_new_tokens=decode_params.max_new_tokens,
        stop=None,
    )
    all_samples: List[GeneralSampleResult] = []
    task_metrics: List[GeneralTaskMetrics] = []

    for task in tasks:
        samples = load_general_samples(
            task,
            max_samples=100,
            seed=seed,
            dataset_cfg=dataset_cfg,
        )
        sample_results: List[GeneralSampleResult] = []
        for sample in samples:
            prompt = _format_multiple_choice_prompt(sample)
            result = model.generate(prompt, generation_config)
            predicted_index = _extract_choice_index(result.completion, len(sample.choices))
            correct = predicted_index == sample.answer_index
            sample_results.append(
                GeneralSampleResult(
                    id=sample.id,
                    task=sample.task,
                    question=sample.question,
                    choices=sample.choices,
                    gold_index=sample.answer_index,
                    predicted_index=predicted_index,
                    prediction_text=result.completion.strip(),
                    correct=correct,
                    latency=result.latency,
                    usage=result.usage,
                )
            )
        metrics = _aggregate_general_metrics(sample_results, task)
        LOG.info(
            "Task %s accuracy %.3f latency %.2fs",
            task,
            metrics.accuracy,
            metrics.avg_latency,
        )
        all_samples.extend(sample_results)
        task_metrics.append(metrics)

    return GeneralEvalResult(task_metrics=task_metrics, samples=all_samples)


def _format_multiple_choice_prompt(sample: GeneralSample) -> str:
    """Create evaluation prompt for multiple choice question."""
    choice_lines = [
        f"{label}. {text}"
        for label, text in zip(CHOICE_LABELS, sample.choices, strict=False)
    ]
    choices_block = "\n".join(choice_lines)
    task_name = sample.task.replace("_", " ").title()
    prompt = (
        f"You are answering a {task_name} multiple-choice question. "
        "Return only the single letter (A, B, C, or D) corresponding to the best answer.\n\n"
        f"Question: {sample.question.strip()}\n\n"
        f"Choices:\n{choices_block}\n\nAnswer:"
    )
    return prompt


def _extract_choice_index(completion: str, num_choices: int) -> int:
    """Parse the first valid choice letter from model completion."""
    completion = completion.strip()
    for char in completion:
        upper = char.upper()
        if upper in CHOICE_LABELS[:num_choices]:
            return CHOICE_LABELS.index(upper)
    return -1


def _aggregate_general_metrics(samples: List[GeneralSampleResult], task: str) -> GeneralTaskMetrics:
    """Summarize metrics for a task."""
    if not samples:
        return GeneralTaskMetrics(
            task=task,
            accuracy=0.0,
            total=0,
            avg_latency=0.0,
            avg_prompt_tokens=0.0,
            avg_completion_tokens=0.0,
        )
    total = len(samples)
    accuracy = sum(1 for sample in samples if sample.correct) / total
    avg_latency = mean(sample.latency for sample in samples)
    avg_prompt_tokens = mean(sample.usage.prompt_tokens for sample in samples)
    avg_completion_tokens = mean(sample.usage.completion_tokens for sample in samples)
    return GeneralTaskMetrics(
        task=task,
        accuracy=accuracy,
        total=total,
        avg_latency=avg_latency,
        avg_prompt_tokens=avg_prompt_tokens,
        avg_completion_tokens=avg_completion_tokens,
    )
