"""Shared evaluation dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from abx.utils.cost import TokenUsage


@dataclass
class GeneralSampleResult:
    """Per-sample record for a general benchmark question."""

    id: str
    task: str
    question: str
    choices: Sequence[str]
    gold_index: int
    predicted_index: int
    prediction_text: str
    correct: bool
    latency: float
    usage: TokenUsage


@dataclass
class GeneralTaskMetrics:
    """Aggregated general benchmark metrics."""

    task: str
    accuracy: float
    total: int
    avg_latency: float
    avg_prompt_tokens: float
    avg_completion_tokens: float

    @classmethod
    def from_dict(cls, payload: dict) -> "GeneralTaskMetrics":
        return cls(**payload)


@dataclass
class GeneralEvalResult:
    """Container for general benchmark evaluation outputs."""

    task_metrics: List[GeneralTaskMetrics] = field(default_factory=list)
    samples: List[GeneralSampleResult] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict) -> "GeneralEvalResult":
        return cls(
            task_metrics=[
                GeneralTaskMetrics.from_dict(item) for item in payload.get("task_metrics", [])
            ],
            samples=[
                GeneralSampleResult(
                    id=item["id"],
                    task=item["task"],
                    question=item["question"],
                    choices=item["choices"],
                    gold_index=item["gold_index"],
                    predicted_index=item["predicted_index"],
                    prediction_text=item["prediction_text"],
                    correct=item["correct"],
                    latency=item["latency"],
                    usage=TokenUsage(
                        prompt_tokens=item["usage"]["prompt_tokens"],
                        completion_tokens=item["usage"]["completion_tokens"],
                    ),
                )
                for item in payload.get("samples", [])
            ],
        )


@dataclass
class NicheSampleResult:
    """Per-sample record for the SpaceQA evaluation."""

    id: str
    question: str
    reference: str
    prediction: str
    em: float
    f1: float
    latency: float
    usage: TokenUsage
    retrieval_chunks: Sequence[str] = field(default_factory=list)


@dataclass
class NicheAggregateMetrics:
    """Aggregated metrics for SpaceQA evaluation."""

    em: float
    f1: float
    avg_latency: float
    avg_prompt_tokens: float
    avg_completion_tokens: float

    @classmethod
    def from_dict(cls, payload: dict) -> "NicheAggregateMetrics":
        return cls(**payload)


@dataclass
class NicheEvalResult:
    """Container for SpaceQA results."""

    metrics: NicheAggregateMetrics
    samples: List[NicheSampleResult]

    @classmethod
    def from_dict(cls, payload: dict) -> "NicheEvalResult":
        return cls(
            metrics=NicheAggregateMetrics.from_dict(payload["metrics"]),
            samples=[
                NicheSampleResult(
                    id=item["id"],
                    question=item["question"],
                    reference=item["reference"],
                    prediction=item["prediction"],
                    em=item["em"],
                    f1=item["f1"],
                    latency=item["latency"],
                    usage=TokenUsage(
                        prompt_tokens=item["usage"]["prompt_tokens"],
                        completion_tokens=item["usage"]["completion_tokens"],
                    ),
                    retrieval_chunks=item.get("retrieval_chunks", []),
                )
                for item in payload.get("samples", [])
            ],
        )


@dataclass
class EvalRunArtifacts:
    """Bundle tying together evaluation results and metadata."""

    decode_params: Dict[str, float]
    general: GeneralEvalResult
    niche: NicheEvalResult

    @classmethod
    def from_dict(cls, payload: dict) -> "EvalRunArtifacts":
        return cls(
            decode_params=payload.get("decode_params", {}),
            general=GeneralEvalResult.from_dict(payload["general"]),
            niche=NicheEvalResult.from_dict(payload["niche"]),
        )
