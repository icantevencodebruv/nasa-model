"""Prepare instruction datasets for LoRA fine-tuning."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from datasets import Dataset
from transformers import PreTrainedTokenizerBase

from abx.io.datasets import NicheSample


PROMPT_TEMPLATE = (
    "You are an expert assistant on NASA's Artemis program, Orion spacecraft, "
    "and Gateway operations. Use only the provided context to answer succinctly."
)


@dataclass
class InstructionExample:
    """Intermediate representation of training example."""

    prompt: str
    answer: str


def build_instruction(
    sample: NicheSample,
    context_lookup: Mapping[str, str] | None = None,
) -> InstructionExample:
    """Craft instruction-style prompt for a SpaceQA sample."""
    context_parts: List[str] = []
    if context_lookup:
        for ctx_id in sample.context_ids:
            text = context_lookup.get(ctx_id)
            if text:
                context_parts.append(text.strip())
    context_block = "\n\nContext:\n" + "\n\n".join(context_parts) if context_parts else ""
    prompt = (
        f"{PROMPT_TEMPLATE}\n{context_block}\n\n"
        f"Question: {sample.question.strip()}\nAnswer:"
    )
    return InstructionExample(prompt=prompt, answer=sample.answer.strip())


def prepare_lora_datasets(
    samples: Sequence[NicheSample],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    val_split: float,
    seed: int,
    context_lookup: Mapping[str, str] | None = None,
) -> Tuple[Dataset, Dataset]:
    """Tokenize samples and return train/validation datasets."""
    rng = random.Random(seed)
    examples = [build_instruction(sample, context_lookup) for sample in samples]
    rng.shuffle(examples)
    val_size = max(1, int(len(examples) * val_split)) if val_split > 0 else 0
    val_examples = examples[:val_size]
    train_examples = examples[val_size:]
    train_dataset = _tokenize_dataset(train_examples, tokenizer, max_length)
    eval_dataset = _tokenize_dataset(val_examples, tokenizer, max_length)
    return train_dataset, eval_dataset


def _tokenize_dataset(
    examples: Sequence[InstructionExample],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dataset:
    tokenized = [_tokenize_example(example, tokenizer, max_length) for example in examples]
    if not tokenized:
        # Create empty dataset with expected columns to avoid downstream crashes.
        tokenized = [
            {
                "input_ids": [],
                "attention_mask": [],
                "labels": [],
            }
        ]
    return Dataset.from_list(tokenized)


def _tokenize_example(
    example: InstructionExample,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dict[str, Iterable[int]]:
    prompt_ids = tokenizer.encode(
        example.prompt,
        add_special_tokens=False,
    )
    answer_ids = tokenizer.encode(
        " " + example.answer,
        add_special_tokens=False,
    )
    eos_id = tokenizer.eos_token_id or tokenizer.pad_token_id
    input_ids = prompt_ids + answer_ids + ([eos_id] if eos_id is not None else [])
    labels_prefix = [-100] * len(prompt_ids)
    labels_answer = answer_ids + ([eos_id] if eos_id is not None else [])
    labels = labels_prefix + labels_answer

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    attention_mask = [1] * len(input_ids)
    pad_id = tokenizer.pad_token_id or eos_id or 0
    if len(input_ids) < max_length:
        pad_size = max_length - len(input_ids)
        input_ids += [pad_id] * pad_size
        attention_mask += [0] * pad_size
        labels += [-100] * pad_size

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
