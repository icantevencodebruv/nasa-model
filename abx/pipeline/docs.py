"""Documentation update helpers for the offline dataset pipeline."""

from __future__ import annotations

from pathlib import Path

from .config import PipelineConfig
from .io_utils import write_text_atomic


README_TEMPLATE = """# SpaceQA Artemis ABX

SpaceQA Artemis ABX delivers a deterministic, offline-first pipeline that converts NASA Artemis, Gateway, and Orion PDFs into train-ready datasets and exercises a guarded tiny training loop on Apple Silicon. Every stage runs locally via Typer commands—no microservices, no cloud dependencies—and produces auditable JSON manifests.

## Prerequisites
- macOS 13+ on Apple Silicon with Python 3.11
- [Poetry](https://python-poetry.org/) for dependency management
- Tesseract + OCRmyPDF on `PATH`
- Raw PDFs staged under `{raw_dir}`
- Optional: local vLLM endpoint if you plan to use the existing evaluation commands

For offline parity, export `HF_DATASETS_OFFLINE=1` when using HuggingFace datasets; the PDF and dataset pipeline never performs online downloads.

## Deterministic PDF → Dataset Pipeline
Run these commands in order for the full corpus (≈100 PDFs):

1. **OCR sandwiching**  
   `poetry run abx pdf ocr --mode {ocr_mode}`  
   Generates searchable PDFs and per-page stats under `{ocr_dir}`. `--mode all` also stores a forced OCR fallback; `--mode none` copies native PDFs unchanged.

2. **Dual-channel extraction**  
   `poetry run abx pdf extract`  
   Emits native (`corpus/extract/native/*.jsonl`) and OCR (`corpus/extract/ocr/*.jsonl`) page blocks with heading/paragraph/caption hints, bounding boxes, and char counts.

3. **Fusion**  
   `poetry run abx pdf fuse`  
   Applies the `{fusion_policy}` policy with `{fusion_tie_break}` tie-breaker to pick `native → ocr_page → ocr_forced` per page while preserving provenance.

4. **Deterministic chunking**  
   `poetry run abx pdf chunk`  
   Writes `{chunks_dir}/metadata.jsonl` (ignored by git) plus a tracked 10-row `sample_metadata.jsonl`. Chunk size={chunk_size}, overlap={chunk_overlap}, with caption blocks kept intact.

5. **Dataset build**  
   `poetry run abx dataset build`  
   Produces `data/train.jsonl` and `data/val.jsonl` using the `{schema_type}` schema. Doc-level splits follow `{schema_split}` with `disjoint_by_doc_id={schema_disjoint}`, and every record carries `{{doc_id, page, chunk_id}}` plus SHA-1 provenance.

6. **Audit gates**  
   `poetry run abx dataset audit`  
   Fails closed if any gate trips: coverage, cleanliness, caption coverage ≥ {caption_threshold:.2f}, token fit (`p95 ≤ {max_seq_len}`), split disjointness, or determinism drift. On failure it writes `reports/dataset_report.md`, `reports/dataset_findings.json`, and `{chunks_dir}/requeue.jsonl`; train/val files remain untouched.

7. **Tiny training guard**  
   `poetry run abx train tiny`  
   Runs a 100-step CPU baseline (batch×grad_accum = 2×8) with fixed seeds (`{trainer_seed}`), JSONL logging, atomic manifests, and checkpoints every {checkpoint_every} steps. A short watchdog probes MPS with `dtype={trainer_dtype}` and falls back to CPU automatically if the first batch stalls. NaN/Inf losses abort before any checkpoint is saved.

Re-running any stage is idempotent: deterministic ordering, fixed seeds, and atomic writes guarantee identical outputs.

## Acceptance Gates & Provenance
- **Coverage:** every PDF page accounted for; gaps populate `corpus/requeue.jsonl`.
- **Cleanliness:** control characters rejected; Unicode normalized.
- **Caption integrity:** each detected caption appears in at least one chunk (`coverage ≥ {caption_threshold:.2f}`).
- **Token fit:** tokenizer stats must satisfy `p95 ≤ {max_seq_len}` with deterministic truncation.
- **Splits:** train/val doc IDs are disjoint (`disjoint_by_doc_id={schema_disjoint}`).
- **Determinism:** `data/dataset_manifest.json` stores counts and SHA-1 hashes; enforcement is set to `{enforce_determinism}`.

## Repository Hygiene
- Raw PDFs, full chunk metadata, datasets, runs, and checkpoints remain local (ignored by git).
- Only configuration (`abx.yml`, `datasets.yaml`), documentation, and the 10-row `corpus/chunks/sample_metadata.jsonl` are tracked.
- Legacy evaluation (`abx eval-*`) and fine-tuning (`abx finetune`) commands stay available and benefit from the new deterministic corpus.

See `DATASETS.md` for schemas, gate details, and re-queue workflows; `REPORTING.md` still covers evaluation reports.
"""


DATASETS_TEMPLATE = """# NASA Dataset Pipeline

This repository keeps the PDF → dataset → tiny training loop deterministic, auditable, and offline. Raw inputs never leave your machine; only tiny samples and manifests live in git.

## Directory Layout
- `{raw_dir}` — raw PDFs (ignored by git).
- `{ocr_dir}` — OCR sandwich PDFs + `<slug>.ocr.json` page stats.
- `{extract_dir}` — channel extractions (`native/*.jsonl`, `ocr/*.jsonl`).
- `{fused_dir}` — fused per-page JSONL with `used` and `source_mix`.
- `{chunks_dir}` — chunk metadata (`metadata.jsonl`, `sample_metadata.jsonl`, `requeue.jsonl`).
- `{data_dir}` — generated datasets (`train.jsonl`, `val.jsonl`, `dataset_manifest.json`).
- `{reports_dir}` — audit outputs (`dataset_report.md`, `dataset_findings.json`).
- `{runs_dir}/tiny` — tiny training checkpoints, logs, manifests.

All heavy artifacts are ignored by git; only the 10-row sample stays versioned.

## Stage Outputs
1. **OCR (`abx pdf ocr`)** → `{ocr_dir}/<slug>.pdf` + `<slug>.ocr.json` capturing native/OCR char counts and decisions.
2. **Extraction (`abx pdf extract`)** → `{extract_dir}/native|ocr/<slug>.jsonl` with ordered blocks, bounding boxes, normalized text, and char lengths.
3. **Fusion (`abx pdf fuse`)** → `{fused_dir}/<slug>.jsonl` recording `used` ("native" | "ocr" | "both") and `source_mix`.
4. **Chunking (`abx pdf chunk`)** → `{chunks_dir}/metadata.jsonl` with deterministic IDs (`slug_p<page>_c<index>`), block types, source mix, char_len, and SHA-1 hashes; `sample_metadata.jsonl` keeps the first 10 rows for illustration.
5. **Dataset build (`abx dataset build`)** → `data/train.jsonl`, `data/val.jsonl`, `data/dataset_manifest.json` (counts, hashes, doc splits).
6. **Audit (`abx dataset audit`)** → `reports/dataset_report.md`, `reports/dataset_findings.json`, optional `{chunks_dir}/requeue.jsonl` describing per-doc fixes.
7. **Tiny training (`abx train tiny`)** → `runs/tiny/checkpoints/step_*.pt`, `runs/tiny/logs/step_log.jsonl`, `runs/tiny/run.json`.

## Dataset Schemas
### SFT-QA (default)
```json
{{
  "id": "qa_000123",
  "doc_id": "artemis_plan",
  "page": 18,
  "chunk_id": "artemis_plan_p18_c2",
  "question": "Provide a concise factual answer about doc artemis_plan page 18 based on the context.",
  "answer": "... truncated to 512 chars ...",
  "context": "... chunk text ..."
}}
```

### Chat schema (`--schema chat`)
```json
{{
  "id": "chat_000045",
  "doc_id": "gateway_overview",
  "page": 7,
  "chunk_id": "gateway_overview_p7_c1",
  "messages": [
    {{"role": "system", "content": "You are a NASA analyst summarizing Artemis documentation."}},
    {{"role": "user", "content": "Context from doc gateway_overview page 7:\\n...\\n\\nSummarize key facts."}}
  ]
}}
```

Both schemas always include `doc_id`, `page`, and `chunk_id`, enabling round-tripping to fused sources.

## Audit Gates
- **Coverage:** every PDF page extracted; gaps land in `requeue.jsonl` with page-level notes.
- **Cleanliness:** control characters blocked before dataset build.
- **Caption integrity:** coverage ratio must be ≥ {caption_threshold:.2f}; missing captions list `doc_id` + `page`.
- **Token fit:** tokenizer stats (`tiktoken` gpt2) must satisfy `p95 ≤ {max_seq_len}`; deterministic truncation applies when needed.
- **Disjoint splits:** enforced (`disjoint_by_doc_id={schema_disjoint}`).
- **Determinism:** `data/dataset_manifest.json` hashes must match previous runs unless enforcement is disabled.
- **Tiny training guard:** NaN/Inf losses or empty train splits abort with actionable errors; manifests are written atomically.

## Re-Queue Workflow
When `abx dataset audit` fails, inspect `{chunks_dir}/requeue.jsonl` for per-document remediation steps, for example:
```json
{{
  "doc_id": "gateway_overview",
  "page": 20,
  "reason": "caption_missing_from_chunks",
  "action": "force_ocr"
}}
```
Apply the suggested fix (e.g., rerun OCR at 400 DPI using `--mode all`), then repeat extract → fuse → chunk → build → audit. Deterministic IDs keep diffs localized.

## Tips
- Keep OCR outputs; reruns skip work when files already exist.
- Use `abx pdf ocr --mode all` for low-density PDFs; the fallback ensures coverage without overwriting the primary sandwich PDF.
- For incremental updates, rerun downstream stages only for affected docs—the deterministic pipeline preserves IDs for unchanged pages.
- Treat the tiny training loop as a smoke test before launching longer fine-tunes or LoRA runs.
"""


def update_repo_docs(config: PipelineConfig, root: Path | None = None) -> None:
    """Update README.md and DATASETS.md using deterministic templates."""
    resolved = config.resolve_paths(root)
    readme = README_TEMPLATE.format(
        raw_dir=str(config.paths.raw_pdf_dir),
        ocr_mode=config.ocr.mode,
        ocr_dir=str(config.paths.ocr_pdf_dir),
        fusion_policy=config.fusion.policy,
        fusion_tie_break=config.fusion.tie_break,
        chunks_dir=str(config.paths.chunks_dir),
        chunk_size=config.chunk.size,
        chunk_overlap=config.chunk.overlap,
        schema_type=config.schema_cfg.type,
        schema_split=config.schema_cfg.split,
        schema_disjoint=config.schema_cfg.disjoint_by_doc_id,
        caption_threshold=config.gates.caption_coverage,
        max_seq_len=config.schema_cfg.max_seq_len,
        trainer_seed=config.trainer.seed,
        checkpoint_every=config.trainer.checkpoint_every,
        trainer_dtype=config.trainer.mps_dtype,
        enforce_determinism=config.gates.enforce_determinism,
    )
    datasets = DATASETS_TEMPLATE.format(
        raw_dir=str(config.paths.raw_pdf_dir),
        ocr_dir=str(config.paths.ocr_pdf_dir),
        extract_dir=str(config.paths.extract_dir),
        fused_dir=str(config.paths.fused_dir),
        chunks_dir=str(config.paths.chunks_dir),
        data_dir=str(config.paths.data_dir),
        reports_dir=str(config.paths.reports_dir),
        runs_dir=str(config.paths.runs_dir),
        caption_threshold=config.gates.caption_coverage,
        max_seq_len=config.schema_cfg.max_seq_len,
        schema_disjoint=config.schema_cfg.disjoint_by_doc_id,
    )
    write_text_atomic(resolved.root / "README.md", readme)
    write_text_atomic(resolved.root / "DATASETS.md", datasets)
