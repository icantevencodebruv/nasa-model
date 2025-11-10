# ABX Repo Hardening Summary

## Key upgrades
- **True GGUF exports:** `tools/export_to_gguf.py` now loads HF configs, applies checkpoints, calls llama.cpp’s `convert_{hf,lora}_to_gguf.py`, optionally quantizes via `llama-quantize`, hashes every input/output, enforces architecture compatibility, and logs tooling/git metadata with deterministic exit codes.
- **Student config + manifests:** `datasets.yaml` gains a `student` block; all pipeline manifests now carry `started_utc`, CLI argv, git SHA, dataset SHA-256s, and llama.cpp runner metadata (binary path, adapter, resolved command). Training runs also emit ready-to-run export plans that default to `student.base_hf_repo`.
- **Eval/compare CLI hardening:** Manual parsers cover `--eval-file/--pdf/--timeout-seconds` and compare flags, llama.cpp runner enforces adapter semantics, captures final commands, and reports timeouts/retries. Eval manifests always include runner metadata plus dataset hashes.
- **Docs + runbook:** README/DATASETS spell out the Distill→Audit→Train→Export→Eval→Compare flow, the new exporter options (merged vs. LoRA, quant choices, exit codes), manual CLI parsing, and adapter environment variables.
- **Repo hygiene:** `.gitignore` now blankets `reports/**` (while allowing curated PDFs), `scripts/abx_inventory.py` archives per-stage runs instead of nuking entire timestamps, and new tests cover exporter flows, CLI parsing, torch/llama engines, and adapter handling.

## Remaining risks
- Exporting 8B+ checkpoints still depends on local RAM/VRAM; the new exporter instantiates HF models on CPU, so plan for high memory usage or add chunked state loading in a follow-up.
- CI currently exercises pytest only; we added black/isort/mypy configs but the repos’ historical formatting drift may require additional cleanup before enabling auto-failures for every path.
- Legacy report trees under `reports/` remain in the repo; they are ignored now, but old PDFs may be stale compared to the new eval/compare layout.

## Suggested next steps
1. Wire the exporter into your orchestration/CI so every full training run immediately produces merged + adapter GGUFs and stores their logs alongside the checkpoints.
2. Expand the eval datasets beyond the 10-row samples and capture golden PDFs under `reports/golden/` so the ignore rules don’t hide critical baselines.
3. Add GPU-aware fast paths (or streaming weight loading) to the exporter to reduce CPU memory pressure when handling >8B checkpoints; document the requirements beside the runbook.
