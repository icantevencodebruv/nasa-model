"""Model interface abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from abx.utils.cost import TokenUsage


@dataclass
class GenerationConfig:
    """Decoding parameters fed into model backends."""

    temperature: float = 0.1
    top_p: float = 0.9
    max_new_tokens: int = 64
    stop: Sequence[str] | None = None


@dataclass
class GenerationResult:
    """Normalized generation response."""

    prompt: str
    completion: str
    usage: TokenUsage
    latency: float
    raw: Dict[str, Any]


@dataclass
class ScoreRequest:
    """Request for log-probability scoring."""

    prompt: str
    completions: Sequence[str]


@dataclass
class ScoreResult:
    """Score result for candidate completions."""

    scores: List[float]
    usage: TokenUsage
    raw: Dict[str, Any]


class ModelInterface(ABC):
    """Abstract base class for model adapters."""

    @abstractmethod
    def generate(self, prompt: str, config: GenerationConfig) -> GenerationResult:
        """Generate from a single prompt."""

    def batch_generate(
        self, prompts: Sequence[str], config: GenerationConfig
    ) -> Sequence[GenerationResult]:
        """Generate for a batch of prompts (default: sequential)."""
        return [self.generate(prompt, config) for prompt in prompts]

    def score(self, request: ScoreRequest) -> ScoreResult:
        """Optional scoring interface; subclasses may override."""
        raise NotImplementedError("This model does not implement scoring.")
