"""Adapter for local Hugging Face checkpoints running on Apple MPS."""

from __future__ import annotations

import logging
from typing import Any, Dict, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig as HFGenConfig

from abx.models.interfaces import GenerationConfig, GenerationResult, ModelInterface
from abx.utils.cost import TokenUsage
from abx.utils.env import default_device
from abx.utils.timing import timer


LOG = logging.getLogger(__name__)


class HFLocalAdapter(ModelInterface):
    """Load a causal LM checkpoint for local inference."""

    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_id: str | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.device = device or default_device()
        if dtype is None:
            dtype = torch.float16 if self.device.type != "cpu" else torch.float32
        tokenizer_name = tokenizer_id or checkpoint_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
        self.tokenizer.padding_side = "left"
        self.tokenizer.add_special_tokens({"pad_token": self.tokenizer.eos_token})
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path, torch_dtype=dtype, device_map=None
        )
        self.model.to(self.device)
        self.model.eval()

    def generate(self, prompt: str, config: GenerationConfig) -> GenerationResult:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        generation_config = HFGenConfig(
            temperature=config.temperature,
            top_p=config.top_p,
            max_new_tokens=config.max_new_tokens,
            do_sample=config.temperature > 0.0,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        with torch.no_grad():
            with timer() as t:
                output_ids = self.model.generate(
                    **inputs,
                    generation_config=generation_config,
                )
        generated = output_ids[0]
        prompt_len = inputs["input_ids"].shape[-1]
        completion_ids = generated[prompt_len:]
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        usage = TokenUsage(
            prompt_tokens=prompt_len,
            completion_tokens=len(completion_ids),
        )
        return GenerationResult(
            prompt=prompt,
            completion=completion_text,
            usage=usage,
            latency=t.seconds,
            raw={"generated_ids": generated.tolist()},
        )

    def batch_generate(
        self, prompts: Sequence[str], config: GenerationConfig
    ) -> Sequence[GenerationResult]:
        results = []
        for prompt in prompts:
            results.append(self.generate(prompt, config))
        return results
