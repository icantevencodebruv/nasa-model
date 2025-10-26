"""Token-based cost proxy utilities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TokenUsage:
    """Track prompt and completion tokens for an interaction."""

    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def estimate_cost(usage: TokenUsage, price_per_1k: float = 0.0) -> float:
    """Estimate monetary cost given a price per 1K tokens."""
    return (usage.total_tokens / 1000.0) * price_per_1k
