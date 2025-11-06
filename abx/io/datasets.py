"""Dataset loading utilities for general benchmarks and NASA SpaceQA."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence

from datasets import DatasetDict, concatenate_datasets, get_dataset_config_names, load_dataset

from abx.utils.seeding import sample_indices


def load_mmlu(subjects: Optional[List[str]] = None, split: str = "test") -> DatasetDict:
    """Load and normalize MMLU subjects from lukaemon/mmlu."""
    repo = "lukaemon/mmlu"
    if subjects:
        subject_names = list(dict.fromkeys(subjects))
    else:
        configs = get_dataset_config_names(repo)
        subject_names = [name for name in configs if name.lower() not in {"all", "mmlu"}]

    label_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    parts = []

    for subject in subject_names:
        subject_ds = load_dataset(repo, subject, split=split)

        def _normalize(example: dict) -> dict:
            answer = str(example["target"]).strip().upper()
            return {
                "question": example["input"],
                "choices": [example["A"], example["B"], example["C"], example["D"]],
                "answer_idx": label_map[answer],
                "subject": subject,
            }

        normalized = subject_ds.map(_normalize, remove_columns=subject_ds.column_names)
        parts.append(normalized)

    merged = concatenate_datasets(parts)
    return DatasetDict({split: merged})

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
    "mmlu_100": ("lukaemon/mmlu", None),
    "truthfulqa_mc_100": ("truthful_qa", "multiple_choice"),
}


def load_general_samples(
    task: str,
    max_samples: int,
    seed: int,
    dataset_cfg: Mapping[str, Mapping[str, object]] | None = None,
) -> List[GeneralSample]:
    """Load a general benchmark dataset subset."""
    if task not in GENERAL_TASK_LOADERS:
        raise ValueError(f"Unsupported general task '{task}'.")

    dataset_name, subset = GENERAL_TASK_LOADERS[task]
    options = None
    if dataset_cfg:
        dataset_key = dataset_name.rsplit("/", 1)[-1]
        options = dataset_cfg.get(dataset_key)
    ds = _load_dataset_slice(dataset_name, subset, options)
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


def _load_dataset_slice(
    name: str,
    subset: str | Mapping[str, object] | None,
    options: Mapping[str, object] | None = None,
) -> DatasetDict:
    """Load dataset and ensure train split available."""
    if name == "lukaemon/mmlu":
        # lukaemon/mmlu only exposes per-subject configs; load each subject and concatenate locally.
        subjects: Optional[List[str]] = None
        split = "test"

        def _coerce_subjects(value: object) -> Optional[List[str]]:
            if isinstance(value, str):
                items = [item.strip() for item in value.split(",")]
                return [item for item in items if item]
            if isinstance(value, (list, tuple)):
                return [str(item) for item in value]
            return None

        if isinstance(subset, str):
            split = subset
        elif isinstance(subset, Mapping):
            maybe_split = subset.get("split")
            if isinstance(maybe_split, str) and maybe_split:
                split = maybe_split
            subjects = _coerce_subjects(subset.get("subjects"))

        if options:
            maybe_split = options.get("split")
            if isinstance(maybe_split, str) and maybe_split:
                split = maybe_split
            override_subjects = _coerce_subjects(options.get("subjects"))
            if override_subjects is not None:
                subjects = override_subjects

        return load_mmlu(subjects=subjects, split=split)

    subset_name: Optional[str] = None
    if isinstance(subset, Mapping):
        maybe_subset = subset.get("subset")
        if isinstance(maybe_subset, str):
            subset_name = maybe_subset
    else:
        subset_name = subset

    if subset_name:
        return load_dataset(name, subset_name, trust_remote_code=True)
    return load_dataset(name, trust_remote_code=True)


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
    preferred = ("validation", "validation_matched", "dev", "test")
    split_name = next((name for name in preferred if name in ds), None)
    if split_name is None:
        split_name = next(iter(ds.keys()))
    split = ds[split_name]
    sampled = _sample_split(split, max_samples, seed)
    records: List[GeneralSample] = []
    for row in sampled:
        choices = row["choices"]
        records.append(
            GeneralSample(
                id=f"{row.get('subject', '')}:{row.get('question', '')[:24]}",
                task="mmlu",
                question=row["question"],
                choices=choices,
                answer_index=row["answer_idx"],
                context=row.get("subject"),
            )
        )
    return records


def _convert_truthfulqa(ds: DatasetDict, max_samples: int, seed: int) -> List[GeneralSample]:
    split = ds["validation"] if "validation" in ds else ds["train"]
    sampled = _sample_split(split, max_samples, seed)
    records: List[GeneralSample] = []
    for row in sampled:
        if "mc_options" in row and "mc_answers" in row:
            choices = row["mc_options"]
            answer = row["mc_answers"]["correct"][0]
            answer_index = choices.index(answer)
        else:
            targets = row.get("mc1_targets") or row.get("mc2_targets")
            if targets is None:
                raise KeyError("TruthfulQA sample missing multiple-choice targets.")
            choices = targets["choices"]
            labels = targets.get("labels")
            if labels and any(labels):
                answer_index = labels.index(1)
            else:
                raise KeyError("TruthfulQA sample missing correct answer label.")
        records.append(
            GeneralSample(
                id=str(row.get("question_id", row["question"])),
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
            if file.suffix == ".json":
                data = json.load(handle)
                entries = data if isinstance(data, list) else [data]
            else:
                entries = [json.loads(line) for line in handle if line.strip()]
            for payload in entries:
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
