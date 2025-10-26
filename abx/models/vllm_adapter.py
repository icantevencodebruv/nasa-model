"""Adapter for vLLM deployments exposing an OpenAI-compatible endpoint."""

from __future__ import annotations

import logging
from typing import Any, Dict, Sequence

import httpx

from abx.models.interfaces import GenerationConfig, GenerationResult, ModelInterface
from abx.utils.cost import TokenUsage
from abx.utils.timing import timer


LOG = logging.getLogger(__name__)


class VLLMAdapter(ModelInterface):
    """HTTP client for local vLLM endpoints."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        timeout: float = 120.0,
        max_batch_size: int = 1,
        headers: Dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.timeout = timeout
        self.max_batch_size = max_batch_size
        self._client = httpx.Client(timeout=timeout, headers=headers or {})

    def generate(self, prompt: str, config: GenerationConfig) -> GenerationResult:
        payload = self._build_payload(prompt, config)
        with timer() as t:
            response = self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
            )
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        content = choice.get("message", {}).get("content", "")
        usage = data.get(
            "usage",
            {"prompt_tokens": 0, "completion_tokens": len(content.split())},
        )
        token_usage = TokenUsage(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )
        return GenerationResult(
            prompt=prompt,
            completion=content,
            usage=token_usage,
            latency=t.seconds,
            raw=data,
        )

    def batch_generate(
        self, prompts: Sequence[str], config: GenerationConfig
    ) -> Sequence[GenerationResult]:
        # vLLM chat/completions does not expose native batching on OpenAI endpoint,
        # so we fall back to sequential generation respecting config seeds.
        results = []
        for prompt in prompts:
            results.append(self.generate(prompt, config))
        return results

    def _build_payload(self, prompt: str, config: GenerationConfig) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_new_tokens,
        }
        if config.stop:
            payload["stop"] = list(config.stop)
        return payload

    def close(self) -> None:
        self._client.close()

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            LOG.debug("Failed to close vLLM adapter", exc_info=True)
