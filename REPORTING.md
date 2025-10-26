# Reporting Overview

The reporting stage renders three PDFs with ReportLab and matplotlib:

- **Base.pdf** — Metrics, plots, and examples from the baseline vLLM model.
- **Finetuned.pdf** — The same content for the LoRA-tuned model.
- **Compare.pdf** (optional) — Side-by-side deltas, bootstrap confidence intervals, and paired t-test p-values.

## Contents
- **Run Info** — Platform, Python, and PyTorch versions, plus MPS availability.
- **General Benchmarks** — Table with accuracy, average latency, and token usage for ARC-Easy-100, HellaSwag-100, MMLU-100, and TruthfulQA-lite. Bar chart visualizes accuracy per task.
- **SpaceQA Metrics** — Exact match, token F1, latency, and token usage table alongside a bar chart.
- **Qualitative Examples** — Up to five question/answer pairs with predictions, metrics, and retrieved context snippets.

The comparison report adds:
- **General Benchmarks Comparison** — Delta table with bootstrap 95% CIs and paired t-test p-values.
- **SpaceQA Comparison** — EM/F1 deltas with statistical tests.
- **Delta Plot** — Aggregated bar chart showing tuned-minus-base shifts with error bars.

All plots are generated under each stage directory (`plots/*.png`) and embedded into the PDFs. Edit `config.report.include_examples` in `abx.yml` to control the number of qualitative examples displayed.
