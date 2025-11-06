"""Dataset assembly and audit pipeline stages."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Sequence, Tuple

import tiktoken

from .config import PipelineConfig
from .io_utils import read_jsonl, write_jsonl_atomic, write_text_atomic
from .pdf_pipeline import PipelineError, slugify


@dataclass(frozen=True)
class DatasetSplit:
    """Train/validation dataset split content and metadata."""

    name: str
    rows: List[dict]
    sha: str


def build_dataset(
    config: PipelineConfig,
    *,
    root: Path | None = None,
    schema_type: str | None = None,
    split_spec: str | None = None,
) -> Dict[str, DatasetSplit]:
    """Build train/val datasets from chunk metadata."""
    resolved = config.resolve_paths(root)
    metadata_path = resolved.chunks_dir / "metadata.jsonl"
    if not metadata_path.exists():
        raise PipelineError("Chunk metadata not found. Run 'abx pdf chunk' first.")
    chunk_rows = list(read_jsonl(metadata_path))
    if not chunk_rows:
        raise PipelineError("Chunk metadata is empty; cannot build dataset.")
    schema = schema_type or config.schema_cfg.type
    if schema not in {"sft_qa", "chat"}:
        raise PipelineError(f"Unsupported schema type '{schema}'.")
    split = split_spec or config.schema_cfg.split
    train_docs, val_docs = _assign_docs_to_splits(chunk_rows, split, config.schema_cfg.disjoint_by_doc_id)
    builder = _build_sft_example if schema == "sft_qa" else _build_chat_example
    train_rows = _assemble_examples(chunk_rows, train_docs, builder)
    val_rows = _assemble_examples(chunk_rows, val_docs, builder)
    data_dir = resolved.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": _materialize_split(data_dir / "train.jsonl", "train", train_rows),
        "val": _materialize_split(data_dir / "val.jsonl", "val", val_rows),
    }
    manifest = {
        "schema": schema,
        "train": {"count": len(train_rows), "sha1": splits["train"].sha},
        "val": {"count": len(val_rows), "sha1": splits["val"].sha},
        "doc_split": {"train": sorted(train_docs), "val": sorted(val_docs)},
    }
    write_text_atomic(
        data_dir / "dataset_manifest.json",
        json.dumps(manifest, indent=2),
    )
    return splits


def _assign_docs_to_splits(
    chunk_rows: Sequence[dict],
    split_spec: str,
    disjoint: bool,
) -> Tuple[Sequence[str], Sequence[str]]:
    docs = sorted({row["doc_id"] for row in chunk_rows})
    if not docs:
        raise PipelineError("No documents discovered in chunk metadata.")
    parts = split_spec.split("/")
    if len(parts) != 2:
        raise PipelineError(f"Invalid split specification '{split_spec}'. Expected format 'train/val'.")
    train_ratio = float(parts[0]) / 100 if "%" in parts[0] else float(parts[0]) / sum(map(float, parts))
    if "%" in parts[0]:
        val_ratio = float(parts[1]) / 100
    else:
        val_ratio = float(parts[1]) / sum(map(float, parts))
    train_count = int(round(len(docs) * train_ratio))
    val_count = int(round(len(docs) * val_ratio))
    if train_count + val_count > len(docs):
        val_count = len(docs) - train_count
    if not disjoint:
        # allow overlap by assigning doc_ids to both sets deterministically
        return docs, docs[:val_count] or docs
    train_docs = docs[:train_count] or docs[:1]
    remaining = [doc for doc in docs if doc not in train_docs]
    if not remaining:
        raise PipelineError("Not enough documents to create a validation split with disjoint doc_ids.")
    val_docs = remaining[:max(val_count, 1)]
    return train_docs, val_docs


def _assemble_examples(
    chunk_rows: Sequence[dict],
    doc_subset: Sequence[str],
    builder,
) -> List[dict]:
    allowed = set(doc_subset)
    filtered = [row for row in chunk_rows if row["doc_id"] in allowed]
    filtered.sort(key=lambda row: (row["doc_id"], row["chunk_id"]))
    rows: List[dict] = []
    for index, row in enumerate(filtered):
        rows.append(builder(index, row))
    return rows


def _build_sft_example(index: int, row: dict) -> dict:
    context = row["text"]
    doc_id = row["doc_id"]
    page = row["page"]
    question = f"Provide a concise factual answer about doc {doc_id} page {page} based on the context."
    answer = _truncate(context, 512)
    return {
        "id": f"qa_{index:06d}",
        "doc_id": doc_id,
        "page": page,
        "chunk_id": row["chunk_id"],
        "question": question,
        "answer": answer,
        "context": context,
    }


def _build_chat_example(index: int, row: dict) -> dict:
    context = row["text"]
    doc_id = row["doc_id"]
    page = row["page"]
    return {
        "id": f"chat_{index:06d}",
        "doc_id": doc_id,
        "page": page,
        "chunk_id": row["chunk_id"],
        "messages": [
            {"role": "system", "content": "You are a NASA analyst summarizing Artemis documentation."},
            {"role": "user", "content": f"Context from doc {doc_id} page {page}:\n{context}\n\nSummarize key facts."},
        ],
    }


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _materialize_split(path: Path, name: str, rows: Sequence[dict]) -> DatasetSplit:
    write_jsonl_atomic(path, rows)
    digest = sha1()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True).encode("utf-8"))
    return DatasetSplit(name=name, rows=list(rows), sha=digest.hexdigest())


def audit_dataset(
    config: PipelineConfig,
    *,
    root: Path | None = None,
) -> Dict[str, object]:
    """Audit dataset gates; returns findings."""
    resolved = config.resolve_paths(root)
    findings: Dict[str, object] = {
        "coverage": [],
        "cleanliness": [],
        "caption_integrity": [],
        "token_fit": {},
        "splits_disjoint": True,
        "determinism": True,
    }
    dataset_dir = resolved.data_dir
    train_path = dataset_dir / "train.jsonl"
    val_path = dataset_dir / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        raise PipelineError("Dataset files not found. Run 'abx dataset build' first.")
    train_rows = list(read_jsonl(train_path))
    val_rows = list(read_jsonl(val_path))
    fused_dir = resolved.fused_dir
    coverage_failures = _check_coverage(resolved, fused_dir)
    cleanliness_failures = _check_cleanliness(train_rows + val_rows)
    caption_failures, caption_ratio = _check_caption_integrity(fused_dir, resolved.chunks_dir)
    token_stats = _compute_token_stats(train_rows + val_rows, config.schema_cfg.max_seq_len)
    token_ok = token_stats["p95"] <= config.schema_cfg.max_seq_len or not config.gates.enforce_token_fit
    disjoint_actual = _check_disjoint(train_rows, val_rows)
    disjoint_ok = disjoint_actual or not config.gates.enforce_disjoint_splits
    determinism_ok = _check_determinism(dataset_dir, train_rows, val_rows, config.gates.enforce_determinism)
    findings["coverage"] = coverage_failures
    findings["cleanliness"] = cleanliness_failures
    findings["caption_integrity"] = {
        "failures": caption_failures,
        "coverage_ratio": caption_ratio,
        "threshold": config.gates.caption_coverage,
    }
    findings["token_fit"] = token_stats
    findings["splits_disjoint"] = disjoint_actual
    findings["determinism"] = determinism_ok
    gates_pass = (
        (not coverage_failures or not config.gates.enforce_coverage)
        and (not cleanliness_failures or not config.gates.enforce_cleanliness)
        and (not caption_failures or caption_ratio >= config.gates.caption_coverage or not config.gates.enforce_coverage)
        and token_ok
        and disjoint_ok
        and determinism_ok
    )
    report_md = resolved.reports_dir / "dataset_report.md"
    report_json = resolved.reports_dir / "dataset_findings.json"
    resolved.reports_dir.mkdir(parents=True, exist_ok=True)
    report_lines = [
        "# Dataset Audit Report",
        "",
        f"* Coverage failures: {len(coverage_failures)}",
        f"* Cleanliness failures: {len(cleanliness_failures)}",
        f"* Caption coverage: {caption_ratio:.3f} (failures={len(caption_failures)})",
        f"* Token stats: {token_stats}",
        f"* Splits disjoint: {disjoint_ok}",
        f"* Determinism check: {determinism_ok}",
        f"* Gates passed: {gates_pass}",
    ]
    write_text_atomic(report_md, "\n".join(report_lines))
    write_text_atomic(report_json, json.dumps(findings, indent=2))
    if not gates_pass:
        requeue_rows = _build_requeue_entries(coverage_failures, cleanliness_failures, caption_failures)
        requeue_path = resolved.chunks_dir / "requeue.jsonl"
        write_jsonl_atomic(requeue_path, requeue_rows)
        raise PipelineError("Dataset audit failed; see dataset_report.md for details.")
    return findings


def _check_coverage(resolved, fused_dir: Path) -> List[dict]:
    failures: List[dict] = []
    from pypdf import PdfReader  # lazy import to avoid overhead when unused

    for raw_pdf in sorted(resolved.raw_pdf_dir.glob("*.pdf")):
        reader = PdfReader(str(raw_pdf))
        expected = len(reader.pages)
        doc_id = slugify(raw_pdf.stem)
        fused_file = fused_dir / f"{doc_id}.jsonl"
        extracted_pages = 0
        if fused_file.exists():
            extracted_pages = sum(1 for _ in read_jsonl(fused_file))
        if extracted_pages != expected:
            failures.append(
                {
                    "doc_id": doc_id,
                    "expected_pages": expected,
                    "extracted_pages": extracted_pages,
                }
            )
    return failures


def _check_cleanliness(rows: Sequence[dict]) -> List[dict]:
    failures: List[dict] = []
    def _has_control(text: str) -> bool:
        return any(ord(ch) < 32 and ch not in {"\t", "\n", "\r"} for ch in text)

    for row in rows:
        fields = [row.get("question", ""), row.get("answer", ""), row.get("context", "")]
        for text in fields:
            if _has_control(text):
                failures.append({"id": row["id"], "field": "text", "reason": "control_char"})
                break
    return failures


def _check_caption_integrity(fused_dir: Path, chunks_dir: Path) -> Tuple[List[dict], float]:
    failures: List[dict] = []
    expected: set[Tuple[str, int]] = set()
    covered: set[Tuple[str, int]] = set()
    for fused_file in sorted(fused_dir.glob("*.jsonl")):
        doc_id = fused_file.stem
        for row in read_jsonl(fused_file):
            has_caption = any(block.get("type") == "caption" for block in row["blocks"])
            if has_caption:
                expected.add((doc_id, row["page"]))
    metadata_path = chunks_dir / "metadata.jsonl"
    if metadata_path.exists():
        for metadata in read_jsonl(metadata_path):
            key = (metadata["doc_id"], metadata["page"])
            if "caption" in metadata.get("block_types", []):
                covered.add(key)
    missing = sorted(expected - covered)
    for doc_id, page in missing:
        failures.append({"doc_id": doc_id, "page": page, "reason": "caption_missing_from_chunks"})
    ratio = 1.0 if not expected else (len(expected) - len(missing)) / len(expected)
    return failures, ratio


def _compute_token_stats(rows: Sequence[dict], max_seq_len: int) -> Dict[str, int]:
    encoding = tiktoken.get_encoding("gpt2")
    lengths = []
    for row in rows:
        text = " ".join([row.get("question", ""), row.get("answer", ""), row.get("context", "")])
        tokens = encoding.encode(text, disallowed_special=())
        lengths.append(len(tokens))
    if not lengths:
        return {"p50": 0, "p95": 0, "p99": 0, "max": 0}
    sorted_lengths = sorted(lengths)
    p50 = int(median(sorted_lengths))
    p95 = sorted_lengths[_percentile_index(sorted_lengths, 0.95)]
    p99 = sorted_lengths[_percentile_index(sorted_lengths, 0.99)]
    stats = {"p50": p50, "p95": p95, "p99": p99, "max": max(sorted_lengths)}
    stats["max_seq_len"] = max_seq_len
    return stats


def _percentile_index(values: Sequence[int], frac: float) -> int:
    if not values:
        return 0
    idx = max(0, min(len(values) - 1, math.ceil(frac * len(values)) - 1))
    return idx


def _check_disjoint(train_rows: Sequence[dict], val_rows: Sequence[dict]) -> bool:
    train_docs = {row["doc_id"] for row in train_rows}
    val_docs = {row["doc_id"] for row in val_rows}
    return train_docs.isdisjoint(val_docs)


def _check_determinism(
    dataset_dir: Path,
    train_rows: Sequence[dict],
    val_rows: Sequence[dict],
    enforce: bool,
) -> bool:
    manifest_path = dataset_dir / "dataset_manifest.json"
    if not manifest_path.exists():
        return True
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest_train = sha1()
    digest_val = sha1()
    for row in train_rows:
        digest_train.update(json.dumps(row, sort_keys=True).encode("utf-8"))
    for row in val_rows:
        digest_val.update(json.dumps(row, sort_keys=True).encode("utf-8"))
    if (
        manifest.get("train", {}).get("sha1") == digest_train.hexdigest()
        and manifest.get("val", {}).get("sha1") == digest_val.hexdigest()
    ):
        return True
    return not enforce


def _build_requeue_entries(*reason_lists: Iterable[dict]) -> List[dict]:
    entries: List[dict] = []
    for reason_list in reason_lists:
        entries.extend(reason_list)
    if not entries:
        return []
    dedup = {(entry.get("doc_id"), entry.get("page"), entry.get("reason")): entry for entry in entries}
    output = []
    for entry in sorted(dedup.values(), key=lambda item: (item.get("doc_id") or "", item.get("page") or 0)):
        output.append(
            {
                "doc_id": entry.get("doc_id"),
                "page": entry.get("page"),
                "reason": entry.get("reason", "audit_failure"),
                "action": "force_ocr" if entry.get("reason", "").startswith("caption") else "inspect",
            }
        )
    return output
