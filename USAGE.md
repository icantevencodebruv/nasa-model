# CLI Usage

The `abx` Typer CLI orchestrates dataset building, teacher distillation, LoRA training, and evaluation. All commands use `datasets.yaml` for configuration.

## Training Pipeline

### Production LoRA Training

```bash
# 1. Prepare distilled dataset
abx dataset build
abx dataset distill --temperature 0.0

# 2. Train Qwen 2.5-1.5B student with LoRA
abx train lora --seed 1337

# 3. Evaluate
abx eval run --eval-file data/val.jsonl --pdf

# 4. Compare to baseline
abx eval compare --a reports/eval/<baseline> --b reports/eval/<student> --pdf
```

### Quick Smoke Test

```bash
# Test training loop with TinyModel (not for production)
abx train smoke-test --seed 42
```

### Deprecated Commands

- `abx finetune` → Use `abx train lora`
- `abx eval-base` / `eval-tuned` → Use `abx eval run` with datasets.yaml
- `abx train full` → Use `abx train lora`
- `abx report` → Use `abx eval compare`

## Dataset Building

### Build Dataset from Chunks

```bash
# Full pipeline from raw PDFs to distilled dataset
abx pdf ocr --mode auto
abx pdf extract
abx pdf fuse
abx pdf chunk
abx dataset build
```

### Run Teacher Distillation

```bash
# Distill all pending samples
abx dataset distill

# Distill with custom settings
abx dataset distill --temperature 0.0 --subset 100
```

### Audit Dataset Quality

```bash
# Run quality gates
abx dataset audit
```

## Evaluation

### Run Student Evaluation

```bash
# Evaluate on validation set
abx eval run --eval-file data/val.jsonl --pdf

# Limit samples and examples
abx eval run --eval-file data/val.jsonl --n 50 --examples 10
```

### Compare Two Evaluations

```bash
# Compare baseline vs trained model
abx eval compare \
  --a reports/eval/20250111-120000 \
  --b reports/eval/20250111-130000 \
  --pdf
```

## Teacher Diagnostics

### Check Teacher Configuration

```bash
# Verify teacher engine and binaries
abx teacher check
```

### Dry-Run Teacher Generation

```bash
# Test teacher on a few docs
abx teacher dry-run --n 5 --temperature 0.0
```

## Configuration

### View Current Config

```bash
cat datasets.yaml
```

### Update Config Value

```bash
abx configure set --key teacher.temperature --value 0.0
```

## Repository Documentation

### Regenerate Docs

```bash
# Update README.md and DATASETS.md
abx repo docs
```

## Legacy vLLM Workflow (Deprecated)

The following commands use `abx.yml` and vLLM for serving models. They will be removed in v2.0:

- `abx eval-base` - Evaluate base model via vLLM
- `abx finetune` - Fine-tune via legacy LoRA workflow
- `abx eval-tuned` - Evaluate tuned model via vLLM
- `abx report` - Generate comparison PDF
- `abx all` - Run full legacy pipeline

**Migration:** Switch to `datasets.yaml` + `abx train lora` + `abx eval run` workflow.
