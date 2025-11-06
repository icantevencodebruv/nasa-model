#!/usr/bin/env python
"""Generate SpaceQA supervised fine-tuning data using the local vLLM baseline."""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Set
import re

import argparse
from rich import box
from rich.console import Console
from rich.table import Table

from abx.config.schema import AbxConfig, load_config
from abx.io.datasets import ChunkMetadata, NicheSample, load_chunk_metadata, load_niche_dataset
from abx.io.validators import validate_niche_samples
from abx.models.interfaces import GenerationConfig
from abx.models.vllm_adapter import VLLMAdapter


DEFAULT_CONFIG_PATH = Path("abx.yml")
DEFAULTS_FILE = Path(__file__).resolve().parents[1] / "abx" / "config" / "defaults.yaml"
DEFAULT_METADATA_PATH = Path("corpus/chunks/metadata.jsonl")
DEFAULT_DATASET_PATH = Path("data/spaceqa_artemis.jsonl")
DEFAULT_SKIP_FILE = Path("data/spaceqa_skip_chunks.txt")

PROMPT_TEMPLATE = """You are generating NASA Artemis training data.
Focus ONLY on the provided document chunk.

Rules:
- Write exactly ONE question-answer pair.
- The question must be factual, specific, and answerable using only the chunk.
- The answer must be concise (<=35 words) and verifiably supported by the chunk.
- Do not speculate or introduce information that is not in the text.
- Treat the chunk as sufficient context; never ask for more information.
- If the chunk is tabular or bulletized, derive a precise question from the provided details.
- Always comply by picking one concrete fact from the chunk and asking about it.
- The chunk contains unclassified NASA material; it is safe to answer.
- Never apologize or refuse; always produce the requested JSON output.
- Return a single JSON object with keys "question" and "answer".
- Do not include explanations or additional fields.
- Failure to follow these instructions is not allowed.

Output format (return exactly this structure, without markdown code fences):
{{"question": "...", "answer": "..."}}

Example:
Chunk:
<<<
Artemis II will send the Orion spacecraft with four astronauts on a lunar flyby using the Space Launch System rocket.
>>>
Output:
{{"question": "Which rocket launches Orion for Artemis II?", "answer": "The Space Launch System rocket launches Orion for Artemis II."}}

Document chunk (doc_id={doc_id}, page={page}):
<<<
{chunk_text}
>>>
"""

console = Console()


class GenerationError(RuntimeError):
    """Raised when an LLM response cannot be parsed or validated."""


def _load_configuration(config_path: Path) -> Tuple[AbxConfig, Path]:
    if not DEFAULTS_FILE.exists():
        raise FileNotFoundError(f"Defaults file missing at {DEFAULTS_FILE}")
    config = load_config(config_path=config_path, defaults_path=DEFAULTS_FILE)
    return config, config.resolved_paths().root


def _ensure_paths(paths: Iterable[Path]) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def _select_chunks(
    chunks: Sequence[ChunkMetadata],
    count: int,
    seed: int,
    exclude: Optional[Sequence[str]] = None,
    include_patterns: Optional[Sequence[str]] = None,
) -> List[ChunkMetadata]:
    if count <= 0:
        raise ValueError("Sample count must be positive.")
    if not chunks:
        raise ValueError("No chunk metadata available.")
    rng = random.Random(seed)
    excluded_ids = set(exclude or [])
    filtered = [
        chunk
        for chunk in chunks
        if _is_viable_chunk(chunk)
        and chunk.chunk_id not in excluded_ids
        and _matches_doc_filter(chunk.doc_id, include_patterns)
    ]
    if not filtered:
        filtered = [chunk for chunk in chunks if chunk.chunk_id not in excluded_ids]
    if not filtered:
        filtered = list(chunks)
    sample_size = min(len(filtered), max(count * 10, count))
    rng.shuffle(filtered)
    return filtered[:sample_size]


def _is_viable_chunk(chunk: ChunkMetadata) -> bool:
    text = chunk.text.strip()
    if len(text) < 120:
        return False
    alpha = sum(1 for ch in text if ch.isalpha())
    if alpha / max(1, len(text)) < 0.4:
        return False
    return True


def _matches_doc_filter(doc_id: str, patterns: Optional[Sequence[str]]) -> bool:
    if not patterns:
        return True
    doc_lower = doc_id.lower()
    return any(pattern in doc_lower for pattern in patterns)


def _build_prompt(chunk: ChunkMetadata) -> str:
    sanitized = chunk.text.strip()
    return PROMPT_TEMPLATE.format(
        doc_id=chunk.doc_id,
        page=chunk.page,
        chunk_text=sanitized,
    )


def _extract_json_block(text: str) -> Dict[str, str]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise GenerationError("No JSON object detected in model response.")
    payload = text[start : end + 1]
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"Failed to decode JSON payload: {exc}") from exc
    if not isinstance(data, dict):
        raise GenerationError("Model response JSON is not an object.")
    return data


def _normalize_pair(data: Dict[str, str]) -> Tuple[str, str]:
    question = str(data.get("question", "")).strip()
    answer = str(data.get("answer", "")).strip()
    if not question:
        raise GenerationError("Model response missing 'question'.")
    if not answer:
        raise GenerationError("Model response missing 'answer'.")
    return question, answer


def _parse_plaintext_response(text: str) -> Optional[Tuple[str, str]]:
    question: Optional[str] = None
    answer: Optional[str] = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cleaned = stripped.lstrip("*•- ").strip()
        lowered = cleaned.lower()
        if question is None and lowered.startswith("question"):
            parts = cleaned.split(":", 1)
            question = parts[1].strip() if len(parts) > 1 else cleaned[len("question") :].strip(" :-")
        elif answer is None and lowered.startswith("answer"):
            parts = cleaned.split(":", 1)
            answer = parts[1].strip() if len(parts) > 1 else cleaned[len("answer") :].strip(" :-")
    if question and answer:
        return question, answer
    return None


def _parse_completion(text: str) -> Tuple[str, str, str]:
    try:
        data = _extract_json_block(text)
        question, answer = _normalize_pair(data)
        return question, answer, "json"
    except GenerationError:
        fallback = _parse_plaintext_response(text)
        if fallback:
            question, answer = fallback
            return question, answer, "text"
        raise GenerationError("No usable content found in model response.")


def _looks_supported(answer: str, chunk_text: str) -> bool:
    normalized_answer = _normalize_for_support(answer)
    normalized_chunk = _normalize_for_support(chunk_text)
    if not normalized_answer or not normalized_chunk:
        return False
    if normalized_answer in normalized_chunk:
        return True
    answer_tokens = [token for token in normalized_answer.split() if len(token) > 3]
    if not answer_tokens:
        digits = re.findall(r"\d+", answer)
        return bool(digits and any(d in chunk_text for d in digits))
    chunk_tokens = set(normalized_chunk.split())
    hits = sum(1 for token in answer_tokens if token in chunk_tokens)
    return hits >= max(1, int(len(answer_tokens) * 0.6))


def _normalize_for_support(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(part for part in normalized.split() if part)


def _prompt_yes_no(message: str, default: bool = True) -> bool:
    choices = "Y/n" if default else "y/N"
    while True:
        response = input(f"{message} [{choices}] ").strip().lower()
        if not response:
            return default
        if response in {"y", "yes"}:
            return True
        if response in {"n", "no"}:
            return False
        console.print("[yellow]Please respond with 'y' or 'n'.[/yellow]")


def _interactive_review(
    chunk: ChunkMetadata,
    question: str,
    answer: str,
) -> bool:
    table = Table(box=box.SIMPLE_HEAVY)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Content", style="white")
    table.add_row("chunk_id", chunk.chunk_id)
    table.add_row("doc_id", chunk.doc_id)
    table.add_row("page", str(chunk.page))
    table.add_row("question", question)
    table.add_row("answer", answer)
    preview = chunk.text.strip().replace("\n", " ")
    if len(preview) > 400:
        preview = preview[:397] + "..."
    table.add_row("chunk preview", preview)
    console.print(table)
    return _prompt_yes_no("Accept this question/answer pair?", default=True)


def _make_id(existing_ids: Iterable[str], index: int) -> str:
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    base_id = f"sft-{timestamp}-{index:03d}"
    if base_id not in existing_ids:
        return base_id
    suffix = 1
    while f"{base_id}-{suffix}" in existing_ids:
        suffix += 1
    return f"{base_id}-{suffix}"


def _append_samples(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    _ensure_paths([path])
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def _update_skip_file(path: Path, existing: Set[str], new_entries: Set[str]) -> Set[str]:
    combined = existing.union(new_entries)
    if not combined:
        if path.exists():
            path.unlink()
            console.print(f"[blue]Cleared skip list at {path}.")
        return set()
    sorted_ids = sorted(combined)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk_id in sorted_ids:
            handle.write(f"{chunk_id}\n")
    console.print(f"[blue]Updated skip list with {len(sorted_ids)} entries at {path}.[/blue]")
    return set(sorted_ids)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate supervised Q&A pairs grounded in corpus chunks."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of chunk samples to attempt.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=41,
        help="Random seed for chunk sampling.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Max retries per chunk when generation or parsing fails.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="ABX configuration file to load.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="Chunk metadata JSONL file.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Output dataset JSONL file.",
    )
    parser.add_argument(
        "--skip-file",
        type=Path,
        default=DEFAULT_SKIP_FILE,
        help="File storing chunk_ids to skip on future runs.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Decoding temperature for question generation.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.8,
        help="Nucleus sampling parameter.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=196,
        help="Maximum new tokens for the generation call.",
    )
    parser.add_argument(
        "--no-interactive",
        action="store_false",
        dest="interactive",
        help="Disable interactive review before saving samples.",
    )
    parser.add_argument(
        "--include-doc",
        action="append",
        default=[],
        help="Restrict sampling to doc_ids containing this substring (case-insensitive). Repeatable.",
    )
    parser.set_defaults(interactive=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Generate supervised Q&A pairs grounded in corpus chunks."""
    args = parse_args(argv)
    count = args.count
    seed = args.seed
    max_attempts = args.max_attempts
    config_path: Path = args.config
    metadata_path: Path = args.metadata
    dataset_path: Path = args.dataset
    temperature: float = args.temperature
    top_p: float = args.top_p
    max_new_tokens: int = args.max_new_tokens
    interactive: bool = args.interactive
    skip_file: Path = args.skip_file
    include_docs: List[str] = [value.lower() for value in args.include_doc] if args.include_doc else []

    try:
        config, _ = _load_configuration(config_path)
    except Exception as exc:  # pragma: no cover - CLI feedback
        console.print(f"[red]Failed to load configuration: {exc}[/red]")
        return 1

    base_model = config.models.base
    adapter = VLLMAdapter(
        base_url=str(base_model.vllm_base_url),
        model_id=base_model.model_id or "unknown-model",
        timeout=base_model.request_timeout,
        max_batch_size=base_model.max_batch_size,
    )
    generation_config = GenerationConfig(
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        stop=None,
    )

    try:
        chunks = load_chunk_metadata(metadata_path)
        existing_samples: List[NicheSample] = []
        if dataset_path.exists():
            existing_samples = load_niche_dataset(dataset_path)
        existing_ids = {sample.id for sample in existing_samples}
        used_context_ids = {
            ctx
            for sample in existing_samples
            for ctx in (sample.context_ids or [])
            if ctx
        }
        skip_ids: Set[str] = set()
        if skip_file and skip_file.exists():
            with skip_file.open("r", encoding="utf-8") as handle:
                skip_ids = {line.strip() for line in handle if line.strip()}
            if skip_ids:
                console.print(f"[blue]Loaded {len(skip_ids)} skipped chunk ids from {skip_file}.[/blue]")

        exclusion_set = used_context_ids.union(skip_ids)
        selected_chunks = _select_chunks(
            chunks,
            count,
            seed,
            exclude=exclusion_set,
            include_patterns=include_docs,
        )
        accepted_rows: List[Dict[str, object]] = []
        failed_chunks: Set[str] = set()
        console.print(
            f"[green]Loaded {len(chunks)} chunks; attempting {len(selected_chunks)} generations.[/green]"
        )

        for idx, chunk in enumerate(selected_chunks, start=1):
            prompt = _build_prompt(chunk)
            success = False

            for attempt in range(1, max_attempts + 1):
                result = None
                try:
                    result = adapter.generate(prompt, generation_config)
                    question, answer, parse_mode = _parse_completion(result.completion)
                except GenerationError as exc:
                    console.print(
                        f"[yellow]Attempt {attempt}/{max_attempts} failed for chunk {chunk.chunk_id}: {exc}[/yellow]"
                    )
                    if result and result.completion:
                        snippet = result.completion.strip()
                        if snippet:
                            preview = snippet if len(snippet) < 240 else snippet[:237] + "..."
                            console.print(f"[dim]{preview}[/dim]")
                    continue
                except Exception as exc:  # pragma: no cover - defensive
                    console.print(
                        f"[red]Unexpected error during generation for {chunk.chunk_id}: {exc}[/red]"
                    )
                    continue

                if parse_mode == "text":
                    console.print(
                        f"[magenta]Parsed plaintext response for {chunk.chunk_id}; converting to dataset format.[/magenta]"
                    )

                if not _looks_supported(answer, chunk.text):
                    console.print(
                        f"[yellow]Discarding candidate for {chunk.chunk_id} because answer may be unsupported.[/yellow]"
                    )
                    console.print(
                        f"[dim]Question: {question}\nAnswer: {answer}[/dim]"
                    )
                    continue

                if interactive and not _interactive_review(chunk, question, answer):
                    console.print(f"[blue]Rejected by reviewer: {chunk.chunk_id}[/blue]")
                    continue

                sample_id = _make_id(existing_ids.union({row["id"] for row in accepted_rows}), idx)
                row = {
                    "id": sample_id,
                    "question": question,
                    "answer": answer,
                    "context_ids": [chunk.chunk_id],
                    "doc_id": chunk.doc_id,
                    "page": chunk.page,
                }
                accepted_rows.append(row)
                console.print(
                    f"[green]Accepted sample {sample_id} for chunk {chunk.chunk_id}[/green]"
                )
                success = True
                break

            if not success:
                console.print(
                    f"[red]Failed to produce a valid sample for chunk {chunk.chunk_id} after {max_attempts} attempts.[/red]"
                )
                failed_chunks.add(chunk.chunk_id)

            if len(accepted_rows) >= count:
                break

        if skip_file:
            skip_ids = _update_skip_file(skip_file, skip_ids, failed_chunks)

        if not accepted_rows:
            console.print("[red]No samples accepted; dataset not modified.[/red]")
            return 1

        # Validate combined dataset before writing.
        combined_samples = existing_samples + [
            NicheSample(
                id=row["id"],
                question=row["question"],
                answer=row["answer"],
                context_ids=row.get("context_ids", []),
            )
            for row in accepted_rows
        ]

        try:
            validate_niche_samples(combined_samples)
        except Exception as exc:  # pragma: no cover - CLI feedback
            console.print(f"[red]Combined dataset validation failed: {exc}[/red]")
            return 1

        _append_samples(dataset_path, accepted_rows)
        console.print(
            f"[green]Appended {len(accepted_rows)} samples to {dataset_path}.[/green]"
        )
    finally:
        adapter.close()

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
