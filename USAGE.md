# CLI Usage

The `abx` Typer CLI orchestrates configuration, evaluation, tuning, and reporting. All commands require MPS availability and default to the configuration stored in `abx.yml`.

## Configure
```bash
poetry run abx configure \
  --base-model-id Qwen/Qwen2.5-1.5B-Instruct \
  --vllm-base-url http://localhost:8000/v1 \
  --niche-dataset ./data/spaceqa_artemis.jsonl \
  --niche-task-type qa
```
Writes/updates `abx.yml` by merging defaults with provided overrides.

## Evaluate Base Model
```bash
poetry run abx eval-base
```
Runs general benchmarks and the NASA SpaceQA niche evaluation against the vLLM-served base model. Artifacts live under `runs/<ts>/base/...`.

## Fine-Tune with LoRA
```bash
poetry run abx finetune
```
Fine-tunes the base model (LoRA rank/alpha/dropout per config) on the niche instruction dataset using Apple MPS. LoRA weights and tokenizer are stored under `runs/<ts>/finetune/tuned-checkpoint/`.

## Evaluate Tuned Model
```bash
poetry run abx eval-tuned
```
Repeats evaluations using the tuned model (vLLM or HF local backend per config). Outputs reside in `runs/<ts>/tuned/...`.

## Generate Reports
```bash
poetry run abx report --outputs Base.pdf Finetuned.pdf --compare Compare.pdf
```
Builds ReportLab PDFs summarizing metrics, plots, and qualitative examples for each stage. Defaults to the most recent run directory unless `--run-dir` is supplied.

## Full Pipeline
```bash
poetry run abx all
```
Runs configuration (assumes `abx.yml` exists), baseline evaluation, LoRA tuning, tuned evaluation, and reporting in sequence under a shared timestamped run directory.
