# SpaceQA Artemis ABX

SpaceQA Artemis ABX is a production-grade, Typer-based CLI that fine-tunes and evaluates Qwen models against NASA Artemis, Gateway, and Orion documentation. It runs locally on Apple Silicon Macs with macOS 13+, leverages vLLM for inference, PEFT/LoRA for tuning on MPS, and produces PDF reports summarizing baseline and tuned model performance.

## Quickstart
sh scripts/env_bootstrap.sh
sh scripts/install_project.sh
sh scripts/runtime_pins.sh
sh scripts/launch_vllm_base.sh
sh scripts/verify_vllm.sh
sh scripts/make_dummy_spaceqa.sh
sh scripts/configure_abx_baseline.sh
sh scripts/run_eval_base.sh

Then provide follow-ups:
mkdir -p corpus/pdf
sh scripts/enable_retrieval.sh
sh scripts/run_eval_base.sh

Then tuned flow:
. .venv/bin/activate; pip install peft safetensors
python scripts/merge_lora.py /absolute/path/to/lora_adapter /absolute/path/to/merged-qwen2p5-tuned
sh scripts/launch_vllm_tuned.sh /absolute/path/to/merged-qwen2p5-tuned
sh scripts/wire_tuned_in_config.sh
sh scripts/run_eval_tuned.sh

Diagnostics:
sh scripts/doctor.sh

## Features
- Deterministic configuration via Pydantic + YAML (`abx.yml`)
- vLLM adapter for OpenAI-compatible endpoints and optional HF local fallback
- General benchmarks: ARC-Easy-100, HellaSwag-100, MMLU-100, TruthfulQA-lite
- Niche SpaceQA evaluation with optional retrieval powered by FAISS TF-IDF index
- LoRA fine-tuning on MPS with early stopping and reproducible seeds
- PDF reporting with ReportLab + matplotlib (Base, Finetuned, optional Compare)
- Artifacts persisted under `runs/<timestamp>/...` for each stage

## Prerequisites
- macOS 13+ on Apple Silicon
- Python 3.11 (managed by `pyenv` or system Python)
- [Poetry](https://python-poetry.org/) for dependency management
- A local vLLM server exposing an OpenAI-compatible endpoint (default `http://localhost:8000/v1`)
- NASA Artemis / Gateway / Orion PDFs placed beneath `./corpus/pdf` (optional for retrieval)

## Data & Model Notes
- Models: defaults target `Qwen/Qwen2.5-1.5B-Instruct` served via vLLM. Ensure you respect the upstream model license when downloading and hosting.
- NASA corpus: drop raw Artemis / Gateway / Orion PDFs into `corpus/raw/` (ignored by git) and keep derived chunks outside version control; see `DATASETS.md` for the full layout.
- Dataset generation: run `poetry run abx dataset build` to regenerate instruction data under `data/`. The repo only tracks a tiny illustrative chunk sample (`corpus/chunks/sample_metadata.jsonl`)—all real artifacts stay local.
- Acceptance gates: the dataset CLI rejects pages with control characters, enforces contiguous page coverage, and records provenance (`doc_id`, page spans, checksum) for every chunk.
- Offline workflow: export `HF_DATASETS_OFFLINE=1` (and point to your caches) before running the CLI to keep HuggingFace lookups fully local.
- MPS stability: long LoRA runs on Apple Silicon can drop to reduced throughput; if that happens, restart the session or set `PYTORCH_ENABLE_MPS_FALLBACK=1` to let PyTorch spill back to CPU while the GPU context recovers.

## Troubleshooting
- Click dual flags (e.g. `--flag/--no-flag`) are reserved for boolean options. Provide integer, string, or enum values with a single long option such as `--mode auto` or `--dpi 400`.
