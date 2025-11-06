"""High-level evaluation orchestration."""

from __future__ import annotations

from typing import Dict

from abx.config.schema import AbxConfig
from abx.eval.general_runner import evaluate_general_tasks
from abx.eval.niche_runner import evaluate_spaceqa
from abx.eval.types import EvalRunArtifacts
from abx.io.datasets import load_niche_dataset
from abx.io.validators import validate_niche_samples
from abx.models.interfaces import ModelInterface
from abx.retrieval.embed import RetrievalIndex


def run_evaluations(
    config: AbxConfig,
    model: ModelInterface,
    seed: int,
    retrieval_index: RetrievalIndex | None,
    chunk_lookup: Dict[str, str],
) -> EvalRunArtifacts:
    """Execute general and niche evaluations returning artifacts for reporting."""
    general_result = evaluate_general_tasks(
        model=model,
        tasks=config.eval.general_tasks,
        decode_params=config.eval.decode_params,
        seed=seed,
        dataset_cfg=config.datasets,
    )

    niche_samples = load_niche_dataset(config.eval.niche.dataset)
    validate_niche_samples(niche_samples)
    niche_result = evaluate_spaceqa(
        model=model,
        samples=niche_samples,
        decode_params=config.eval.decode_params,
        retrieval_config=config.retrieval,
        retrieval_index=retrieval_index,
        chunk_lookup=chunk_lookup,
    )

    return EvalRunArtifacts(
        decode_params=config.eval.decode_params.model_dump(),
        general=general_result,
        niche=niche_result,
    )
