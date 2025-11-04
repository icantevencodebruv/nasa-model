"""Dataset loading utilities for general benchmarks and NASA SpaceQA."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from datasets import DatasetDict, load_dataset

from abx.utils.seeding import sample_indices


@dataclass
class GeneralSample:
    """Representation of a multiple-choice evaluation sample."""

    id: str
    task: str
    question: str
    choices: Sequence[str]
    answer_index: int
    context: str | None = None


@dataclass
class NicheSample:
    """SpaceQA-style short-answer evaluation sample."""

    id: str
    question: str
    answer: str
    context_ids: Sequence[str]


@dataclass
class ChunkMetadata:
    """Metadata produced by the PDF chunking step."""

    chunk_id: str
    doc_id: str
    page: int
    text: str
    source_url: str | None = None


GENERAL_TASK_LOADERS = {
    "arc_easy_100": ("ai2_arc", "ARC-Easy"),
    "hellaswag_100": ("hellaswag", None),
    "mmlu_100": ("lukaemon/mmlu", "all"),
    "truthfulqa_mc_100": ("truthful_qa", "multiple_choice"),
}


def load_general_samples(task: str, max_samples: int, seed: int) -> List[GeneralSample]:
    """Load a general benchmark dataset subset."""
    if task not in GENERAL_TASK_LOADERS:
        raise ValueError(f"Unsupported general task '{task}'.")

    dataset_name, subset = GENERAL_TASK_LOADERS[task]
    ds = _load_dataset_slice(dataset_name, subset)
    if task == "arc_easy_100":
        records = _convert_arc(ds, max_samples, seed)
    elif task == "hellaswag_100":
        records = _convert_hellaswag(ds, max_samples, seed)
    elif task == "mmlu_100":
        records = _convert_mmlu(ds, max_samples, seed)
    elif task == "truthfulqa_mc_100":
        records = _convert_truthfulqa(ds, max_samples, seed)
    else:  # pragma: no cover - defensive
        raise ValueError(f"No conversion implemented for '{task}'.")
    return records


def _load_dataset_slice(name: str, subset: str | None) -> DatasetDict:
    """Load dataset and ensure train split available."""
    if subset:
        ds = load_dataset(name, subset, trust_remote_code=True)
    else:
        ds = load_dataset(name, trust_remote_code=True)
    return ds


def _sample_split(dataset: Iterable[dict], max_samples: int, seed: int) -> List[dict]:
    rows = list(dataset)
    indices = list(sample_indices(len(rows), max_samples, seed))
    return [rows[i] for i in indices]


def _convert_arc(ds: DatasetDict, max_samples: int, seed: int) -> List[GeneralSample]:
    split = ds["validation"] if "validation" in ds else ds["train"]
    sampled = _sample_split(split, max_samples, seed)
    records: List[GeneralSample] = []
    for row in sampled:
        labels = row["choices"]["label"]
        mapping = {}
        for idx, label in enumerate(labels):
            normalized = label.strip()
            mapping[normalized] = idx
            mapping[normalized.upper()] = idx
            mapping[normalized.lower()] = idx
        answer_key = row["answerKey"].strip()
        if answer_key not in mapping and answer_key.isdigit():
            mapping[answer_key] = int(answer_key) - 1
        if answer_key not in mapping:
            raise KeyError(
                f"Answer key '{answer_key}' not found in choices {labels} for sample {row.get('id')}"
            )
        choices = row["choices"]["text"]
        records.append(
            GeneralSample(
                id=str(row.get("id", row.get("question"))),
                task="arc_easy",
                question=row["question"],
                choices=choices,
                answer_index=mapping[answer_key],
                context=None,
            )
        )
    return records


def _convert_hellaswag(ds: DatasetDict, max_samples: int, seed: int) -> List[GeneralSample]:
    split = ds["validation"]
    sampled = _sample_split(split, max_samples, seed)
    records: List[GeneralSample] = []
    for row in sampled:
        question = f"{row['ctx_a']} {row['ctx_b']}".strip()
        records.append(
            GeneralSample(
                id=str(row["ind"]),
                task="hellaswag",
                question=question,
                choices=row["endings"],
                answer_index=row["label"],
                context=None,
            )
        )
    return records


def _convert_mmlu(ds: DatasetDict, max_samples: int, seed: int) -> List[GeneralSample]:
    # Combine validation splits across subjects, sample, and convert to uniform format.
    merged: List[dict] = []
    for subset_name, subset_ds in ds.items():
        if subset_name.startswith("test"):
            continue
        merged.extend(subset_ds)
    sampled = _sample_split(merged, max_samples, seed)
    options = ["A", "B", "C", "D"]
    records: List[GeneralSample] = []
    for row in sampled:
        choices = [row[f"choice{idx}"] for idx in range(4)]
        label = options.index(row["answer"])
        records.append(
            GeneralSample(
                id=row.get("question", "")[:24],
                task="mmlu",
                question=row["question"],
                choices=choices,
                answer_index=label,
                context=row.get("subject"),
            )
        )
    return records


def _convert_truthfulqa(ds: DatasetDict, max_samples: int, seed: int) -> List[GeneralSample]:
    split = ds["validation"] if "validation" in ds else ds["train"]
    sampled = _sample_split(split, max_samples, seed)
    records: List[GeneralSample] = []
    for row in sampled:
        choices = row["mc_options"]
        answer = row["mc_answers"]["correct"][0]
        answer_index = choices.index(answer)
        records.append(
            GeneralSample(
                id=row["question_id"],
                task="truthfulqa",
                question=row["question"],
                choices=choices,
                answer_index=answer_index,
                context=None,
            )
        )
    return records


def load_niche_dataset(path: Path) -> List[NicheSample]:
    """Load the niche NASA SpaceQA dataset from JSONL."""
    records: List[NicheSample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            records.append(
                NicheSample(
                    id=payload["id"],
                    question=payload["question"],
                    answer=payload["answer"],
                    context_ids=payload.get("context_ids", []),
                )
            )
    return records


def load_chunk_metadata(path: Path | str) -> List[ChunkMetadata]:
    """Load chunk metadata from JSONL or JSON files."""
    path = Path(path)
    if not path.exists():
        return []
    records: List[ChunkMetadata] = []
    if path.is_dir():
        files = list(path.glob("*.jsonl")) + list(path.glob("*.json"))
    else:
        files = [path]
    for file in files:
        with file.open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = json.loads(line)
                records.append(
                    ChunkMetadata(
                        chunk_id=payload["chunk_id"],
                        doc_id=payload["doc_id"],
                        page=int(payload["page"]),
                        text=payload["text"],
                        source_url=payload.get("source_url"),
                    )
                )
    return records
