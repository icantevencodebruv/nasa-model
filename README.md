# SpaceQA Artemis ABX

SpaceQA Artemis ABX delivers a deterministic, offline-first pipeline that converts NASA Artemis, Gateway, and Orion PDFs into train-ready datasets and exercises LoRA fine-tuning on Apple Silicon. Every stage runs locally via Typer commands—no microservices, no cloud dependencies—and produces auditable JSON manifests.

## Architecture

**Teacher → Student Distillation Pipeline:**

1. **Teacher Model**: Llama 3.1-8B-Instruct (Q4_K_M quantized via llama.cpp)
   - Path: `models/llama3.1-8b-instruct-q4_k_m.gguf`
   - Role: Generate high-quality answers from context chunks (dataset distillation)
   - Engine: llama.cpp offline generation with temperature=0.0

2. **Student Model**: Qwen 2.5-1.5B-Instruct (fine-tuned with LoRA)
   - Base: `Qwen/Qwen2.5-1.5B-Instruct` from HuggingFace
   - Role: Learn to mimic teacher answers on NASA domain
   - Training: LoRA (rank=8, alpha=16) → export to GGUF → evaluation

**Workflow**: PDF corpus → distilled dataset (via Llama teacher) → LoRA training (Qwen student) → GGUF export → evaluation with llama.cpp

## Prerequisites
- macOS 13+ on Apple Silicon with Python 3.11
- [Poetry](https://python-poetry.org/) for dependency management
- Tesseract + OCRmyPDF on `PATH`
- Raw PDFs staged under `corpus/raw`
- Local llama.cpp build plus quantized teacher model at `models/llama3.1-8b-instruct-q4_k_m.gguf`
- Optional: local vLLM endpoint if you plan to use the legacy evaluation commands

For offline parity, export `HF_DATASETS_OFFLINE=1` when using HuggingFace datasets; the PDF and dataset pipeline never performs online downloads.

## Deterministic PDF → Dataset Pipeline
Run these commands in order for the full corpus (≈100 PDFs):

1. **OCR sandwiching**  
   `poetry run abx pdf ocr --mode auto`  
   Generates searchable PDFs and per-page stats under `corpus/ocr`. `--mode all` also stores a forced OCR fallback; `--mode none` copies native PDFs unchanged.

2. **Dual-channel extraction**  
   `poetry run abx pdf extract`  
   Emits native (`corpus/extract/native/*.jsonl`) and OCR (`corpus/extract/ocr/*.jsonl`) page blocks with heading/paragraph/caption hints, bounding boxes, and char counts.

3. **Fusion**  
   `poetry run abx pdf fuse`  
   Applies the `prefer_native` policy with `cleaner_string` tie-breaker to pick `native → ocr_page → ocr_forced` per page while preserving provenance.

4. **Deterministic chunking**  
   `poetry run abx pdf chunk`  
   Writes `corpus/chunks/metadata.jsonl` (ignored by git) plus a tracked 10-row `sample_metadata.jsonl`. Chunk size=1200, overlap=200, with caption blocks kept intact.

5. **Dataset build**  
   `poetry run abx dataset build`  
   Emits `data/train.jsonl` and `data/val.jsonl` using the `sft_qa` schema with `distill_status=pending` answers (enable `--legacy-answer` only for debugging). Doc-level splits follow `90/10` with `disjoint_by_doc_id=True`, and every record carries `{doc_id, page, chunk_id}` plus SHA-256 provenance. `data/dataset_manifest.json` now records the stage, UTC timestamp, CLI argv, git SHA, config snapshot, split counts, SHA-256 digests, and doc assignments for determinism tracking.

6. **Teacher distillation**  
   `poetry run abx dataset distill`  
   Wraps the offline `llama.cpp` teacher (llama.cpp) in deterministic mode (`temp=0`, prompt SHA-1 caching) to paraphrase each chunk into a 2–4 sentence answer. Length, forbidden-prefix, and overlap gates log rejects to `corpus/chunks/distill_requeue.jsonl` while `data/distill_stats.json` captures cache hit-rates. Each `runs/<stamp>/distill/manifest.json` now records the stage metadata, CLI argv, git SHA, config snapshot, dataset hashes, and the exact llama.cpp command (including any `--lora` adapter) used for reproducibility.

7. **Audit gates**  
   `poetry run abx dataset audit`  
   Fails closed if any gate trips: coverage, cleanliness, caption coverage ≥ 1.00, token fit (`p95 ≤ 2048`), split disjointness, determinism drift, context-ID linkage, or answer-quality thresholds. On failure it writes `reports/dataset_report.md`, `reports/dataset_findings.json`, and `corpus/chunks/requeue.jsonl`; train/val files remain untouched.

8. **Tiny training guard**  
   `poetry run abx train tiny`  
   Runs a 100-step CPU baseline (batch×grad_accum = 2×8) with fixed seeds (`1337`), JSONL logging, atomic manifests under `runs/<timestamp>/training/`, and checkpoints every 25 steps. A short watchdog probes MPS with `dtype=bfloat16` and falls back to CPU automatically if the first batch stalls. NaN/Inf losses abort before any checkpoint is saved.

Re-running any stage is idempotent: deterministic ordering, fixed seeds, and atomic writes guarantee identical outputs.

## Quickstart Distill→Train

```bash
# 0) Environment
poetry install

# 1) Place teacher model + llama.cpp binary
# Expected layout:
#   models/llama.cpp/llama-binary                         # executable
#   models/llama3.1-8b-instruct-q4_k_m.gguf               # Llama 3.1-8B teacher
chmod +x models/llama.cpp/llama-binary

# 2) Sanity check teacher
ABX_TEACHER_STUB=1 poetry run abx teacher check --temperature 0.2 --ctx-window 4096

# 3) Distill (stub or real). Use --subset during smoke run.
# Stub:
ABX_TEACHER_STUB=1 poetry run abx dataset distill --subset 5 --n 3 --max-per-doc 2
# Real:
poetry run abx dataset distill --subset 50 --n 200 --max-per-doc 5 --temperature 0.2 --ctx-window 4096

# 4) Audit
poetry run abx dataset audit

# 5) Smoke test (optional - uses TinyModel, not production)
poetry run abx train smoke-test --seed 1337

# 6) Tests
poetry run pytest -q
```

## LoRA Training (Production)

For production training with the Qwen 2.5-1.5B student model:

1. **Prepare distilled dataset**: `poetry run abx dataset build && poetry run abx dataset distill --temperature 0.0`
2. **Train with LoRA**: `poetry run abx train lora --seed 1337`
   - Loads `Qwen/Qwen2.5-1.5B-Instruct` from HuggingFace
   - Applies LoRA adapters (rank=8, alpha=16, dropout=0.05)
   - Saves checkpoints to `runs/<stamp>/lora_training/checkpoints/`
3. **Export to GGUF**: Auto-prompted after training, or run manually (see below)
4. **Evaluate**: `poetry run abx eval run --eval-file data/val.jsonl --pdf`

**Smoke Test**: `poetry run abx train smoke-test` runs a 100-step sanity check with TinyModel (NOT for production—use `abx train lora` for real training).

## End-to-End Runbook (Distill → Train → Export → Eval → Compare)
```bash
set -euo pipefail
cd /path/to/nasa-model-1
export LLAMA_CPP_BIN="models/llama.cpp/llama-binary/llama-cli"

# 0) Dependencies
poetry install
poetry run pytest -q

# 1) Export latest LoRA checkpoint into a merged GGUF
BASE_HF="Qwen/Qwen2.5-1.5B-Instruct"
CKPT="$(ls -1d runs/*/lora_training/checkpoints | sort -V | tail -n1)"
poetry run python tools/export_to_gguf.py \
  --checkpoint "$CKPT" \
  --base-hf "$BASE_HF" \
  --out models/student/finetuned.gguf \
  --quant Q4_K_M

# 2) Promote the latest distilled val split into an eval file
cp -f runs/*/dataset/val.jsonl data/eval.jsonl

# 3) Baseline eval (no adapter)
export ABX_STUDENT_NO_ADAPTER=1
yq -iy '.student.model_path="models/llama3.1-8b-instruct-q4_k_m.gguf"' datasets.yaml
poetry run abx eval run --eval-file data/eval.jsonl --pdf --timeout-seconds 36000
BASE_DIR="$(ls -d reports/eval/* | tail -n1)"

# 4) Trained eval (merged GGUF)
unset ABX_STUDENT_NO_ADAPTER
yq -iy '.student.model_path="models/student/finetuned.gguf"' datasets.yaml
poetry run abx eval run --eval-file data/eval.jsonl --pdf --timeout-seconds 36000
TRAINED_DIR="$(ls -d reports/eval/* | tail -n1)"

# 5) Compare + PDF
poetry run abx eval compare --a "$BASE_DIR" --b "$TRAINED_DIR" --pdf
CMP_DIR="$(ls -d reports/eval_compare/* | tail -n1)"

# 6) Surface artifacts
printf "BASE=%s\nTRAINED=%s\nCOMPARE=%s\n" "$BASE_DIR" "$TRAINED_DIR" "$CMP_DIR"
ls -lh "$BASE_DIR/report.pdf" "$TRAINED_DIR/report.pdf" "$CMP_DIR/report_compare.pdf"
jq -C '.' "$BASE_DIR/metrics.json" | head -n 30
jq -C '.' "$TRAINED_DIR/metrics.json" | head -n 30
jq -C '.' "$CMP_DIR/compare.json" | head -n 60
```
Every eval/compare manifest now records CLI argv, git SHA, UTC timestamps, dataset hashes, runner metadata (engine, binary path, llama.cpp command, adapter path), and timings so you can prove which student weights produced each PDF. The post-runbook checksum checks (`shasum -a 256`) ensure the exported student GGUF diverges from the base, and `jq -r '.runner.llama_cmd'` confirms the trained eval actually pointed at `models/student/finetuned.gguf` (or passed `--lora` when evaluating adapters).

## Export to GGUF for Eval

LoRA training auto-prompts for GGUF export after completion. To export manually:

```bash
poetry run python tools/export_to_gguf.py \
  --checkpoint runs/20251109-195516/lora_training/checkpoints \
  --base-hf Qwen/Qwen2.5-1.5B-Instruct \
  --out models/student/finetuned.gguf \
  --quant Q4_K_M
```

Exports accept two mutually-exclusive modes:

- **Merged student (`--out`)** – Requires `--base-hf <repo|local>`, loads the HF config, applies the LoRA checkpoint deltas, saves to a temp HF directory, runs llama.cpp's `convert-hf-to-gguf.py`, and (optionally) quantizes with `llama-quantize` via `--quant {Q4_K_M,Q5_K_M,Q8_0}`.
- **Adapter (`--lora`)** – Calls llama.cpp's `convert-lora-to-gguf.py` on the LoRA directory and leaves the base untouched (`--quant` is rejected here).

Exit codes: `0` success, `2` incompatible architecture (hidden size / n_head / vocab mismatch), `3` tiny checkpoint guard (≤100 steps w/out `--force`), `4` missing llama.cpp tooling. Every run writes `<output>.json` with CLI argv, git SHA, timestamps, SHA-256 hashes for checkpoint/base/output, architecture snapshots, and tool paths (`convert_*`, `llama-quantize`) so downstream manifests can cite the exact artifact.

## Evaluation
`poetry run abx eval run --eval-file data/eval.jsonl --pdf` seeds the llama.cpp-backed student with `project.seed`, answers each `{input_text,target_text}` row, and writes `reports/eval/<stamp>/metrics.json`, `examples.jsonl`, `report.md`, and (optionally) `report.pdf`. Metrics cover EM/F1/ROUGE-L, length + overlap buckets, and top failure clusters, while the examples file captures per-row scores. Use `--n` to cap rows, `--examples` to control how many best/worst predictions land in the report, and `--timeout-seconds` (default `36000`) to cap long llama.cpp runs; every invocation records CLI argv, git SHA, runner metadata, and timestamps in `manifest.json`. The `student` block in `datasets.yaml` now drives eval defaults (`engine`, `model_path`, `binary_path`, optional adapter); when omitted it automatically mirrors the `teacher` section for backwards compatibility. (Eval CLI flags are parsed manually before Typer sees them—pass them exactly as shown. If `reportlab` is unavailable the command emits a warning, skips the PDF, and still exits 0.)

## Evaluation: Compare
`poetry run abx eval compare --a reports/eval/<baseline> --b reports/eval/<trained> --pdf` lines up any two eval directories, computes EM/F1/ROUGE/count deltas, and emits `reports/eval_compare/<stamp>/compare.json`, `report_compare.md`, and (optionally) `report_compare.pdf`. The diff summary also includes sample rows pulled from both `examples.jsonl` files so you can inspect behavioral changes. Point `ABX_STUDENT_ADAPTER=/path/to/lora` at finetuned weights for the trained run, and flip `ABX_STUDENT_NO_ADAPTER=1` whenever you need a no-adapter baseline. (Manual parser rules apply here too: `--a`, `--b`, `--out-dir`, and `--pdf` are parsed before Typer sees them.)

## Student adapters & exports
- Set `ABX_STUDENT_ADAPTER=/path/to/adapter.gguf` (or `.safetensors`) to pass `--lora` straight through to `llama.cpp`. The resolved path is recorded in every distill/eval manifest together with the exact llama.cpp command.
- Set `ABX_STUDENT_NO_ADAPTER=1` to enforce a baseline run; the CLI errors if both overrides are present to prevent footguns.
- Raw `.pt` checkpoints are intentionally rejected—`llama.cpp` cannot load them. Use `tools/export_to_gguf.py` (or the command recorded in `runs/<stamp>/training/export.json`) to turn checkpoints into either merged students (`--out`) or standalone adapters (`--lora`). Each run logs hashes + timings next to the output so you can cite the exact artifact later on.

## Acceptance Gates & Provenance
- **Coverage:** every PDF page accounted for; gaps populate `corpus/requeue.jsonl`.
- **Cleanliness:** control characters rejected; Unicode normalized.
- **Caption integrity:** each detected caption appears in at least one chunk (`coverage ≥ 1.00`).
- **Answer quality:** answers meet `80` char minimum, avoid forbidden prefixes, and stay below overlap ceilings (`LCS ≤ 0.55` / `Jaccard4 ≤ 0.7`).
- **Token fit:** tokenizer stats must satisfy `p95 ≤ 2048` with deterministic truncation.
- **Splits:** train/val doc IDs are disjoint (`disjoint_by_doc_id=True`).
- **Determinism:** `data/dataset_manifest.json` now tracks counts plus SHA-256 hashes alongside the full CLI/git/config snapshot; enforcement is set to `True`.

## Repository Hygiene
- Raw PDFs, full chunk metadata, datasets, runs, and checkpoints remain local (ignored by git).
- Only configuration (`abx.yml`, `datasets.yaml`), documentation, and the 10-row `corpus/chunks/sample_metadata.jsonl` are tracked.
- Legacy evaluation (`abx eval-*`) and fine-tuning (`abx finetune`) commands stay available and benefit from the new deterministic corpus.

See `DATASETS.md` for schemas, gate details, and re-queue workflows; `REPORTING.md` still covers evaluation reports.
