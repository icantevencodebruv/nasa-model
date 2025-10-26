"""SpaceQA evaluation pipeline with optional retrieval augmentation."""

from __future__ import annotations

import logging
import re
import string
from statistics import mean
from typing import Dict, List, Sequence

from abx.config.schema import EvalDecodeParams, RetrievalConfig
from abx.eval.types import (
    NicheAggregateMetrics,
    NicheEvalResult,
    NicheSampleResult,
)
from abx.io.datasets import NicheSample
from abx.models.interfaces import GenerationConfig, ModelInterface
from abx.retrieval.embed import RetrievalIndex
from abx.retrieval.retrieve import retrieve_top_k


LOG = logging.getLogger(__name__)


def evaluate_spaceqa(
    model: ModelInterface,
    samples: Sequence[NicheSample],
    decode_params: EvalDecodeParams,
    retrieval_config: RetrievalConfig,
    retrieval_index: RetrievalIndex | None,
    chunk_lookup: Dict[str, str],
) -> NicheEvalResult:
    """Evaluate the SpaceQA dataset."""
    generation_config = GenerationConfig(
        temperature=decode_params.temperature,
        top_p=decode_params.top_p,
        max_new_tokens=decode_params.max_new_tokens,
    )
    sample_results: List[NicheSampleResult] = []
    for sample in samples:
        retrieved_texts: List[str] = []
        if retrieval_config.enabled and retrieval_index:
            retrieved = retrieve_top_k(
                sample.question,
                retrieval_index,
                top_k=retrieval_config.top_k,
            )
            retrieved_texts = [chunk.text for chunk in retrieved]
        elif sample.context_ids:
            retrieved_texts = [
                chunk_lookup[cid]
                for cid in sample.context_ids
                if cid in chunk_lookup
            ]
        prompt = _format_spaceqa_prompt(sample.question, retrieved_texts)
        result = model.generate(prompt, generation_config)
        prediction = result.completion.strip()
        em = exact_match(prediction, sample.answer)
        f1 = f1_score(prediction, sample.answer)
        sample_results.append(
            NicheSampleResult(
                id=sample.id,
                question=sample.question,
                reference=sample.answer,
                prediction=prediction,
                em=em,
                f1=f1,
                latency=result.latency,
                usage=result.usage,
                retrieval_chunks=retrieved_texts,
            )
        )
    metrics = _aggregate_spaceqa(sample_results)
    LOG.info(
        "SpaceQA metrics EM %.3f F1 %.3f latency %.2fs",
        metrics.em,
        metrics.f1,
        metrics.avg_latency,
    )
    return NicheEvalResult(metrics=metrics, samples=sample_results)


def _format_spaceqa_prompt(question: str, contexts: Sequence[str]) -> str:
    context_block = ""
    if contexts:
        context_block = "\n\nContext:\n" + "\n---\n".join(contexts[:3])
    return (
        "You are a mission specialist answering factual questions about NASA's "
        "Artemis program. Provide terse, factual answers grounded in the context "
        "when available.\n"
        f"{context_block}\n\nQuestion: {question.strip()}\nAnswer:"
    )


def _normalize(text: str) -> str:
    """Lowercase text, remove punctuation/articles, and extra whitespace."""
    def remove_articles(s: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def white_space_fix(s: str) -> str:
        return " ".join(s.split())

    def remove_punc(s: str) -> str:
        return s.translate(str.maketrans("", "", string.punctuation))

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def exact_match(prediction: str, reference: str) -> float:
    return float(_normalize(prediction) == _normalize(reference))


def f1_score(prediction: str, reference: str) -> float:
    pred_tokens = _normalize(prediction).split()
    ref_tokens = _normalize(reference).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = set(pred_tokens) & set(ref_tokens)
    num_same = sum(min(pred_tokens.count(token), ref_tokens.count(token)) for token in common)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _aggregate_spaceqa(samples: Sequence[NicheSampleResult]) -> NicheAggregateMetrics:
    if not samples:
        return NicheAggregateMetrics(
            em=0.0,
            f1=0.0,
            avg_latency=0.0,
            avg_prompt_tokens=0.0,
            avg_completion_tokens=0.0,
        )
    em = mean(sample.em for sample in samples)
    f1 = mean(sample.f1 for sample in samples)
    avg_latency = mean(sample.latency for sample in samples)
    avg_prompt_tokens = mean(sample.usage.prompt_tokens for sample in samples)
    avg_completion_tokens = mean(sample.usage.completion_tokens for sample in samples)
    return NicheAggregateMetrics(
        em=em,
        f1=f1,
        avg_latency=avg_latency,
        avg_prompt_tokens=avg_prompt_tokens,
        avg_completion_tokens=avg_completion_tokens,
    )
