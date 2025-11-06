# SpaceQA Dataset Workflow

This repository keeps the generation pipeline reproducible while leaving raw material off git. Use this guide to place source documents, rebuild chunk metadata, and regenerate the supervised fine-tuning (SFT) dataset.

## Directory Layout
- `corpus/raw/` – drop unprocessed Artemis / Gateway / Orion PDFs here. The folder is ignored by git; never commit original documents.
- `corpus/extracted/` – optional intermediate text dumps. Safe to delete; ignored by git.
- `corpus/chunks/` – chunk metadata outputs. The large `metadata.jsonl`/`metadata.json` files stay untracked; only `sample_metadata.jsonl` ships as an example.
- `data/` – generated SFT/Eval JSONL files plus optional skip lists. Everything under `data/*.jsonl` is ignored except local copies you create.
- `runs/`, `logs/`, `checkpoints/` – runtime artifacts from evaluations/tuning. These remain local and are excluded from version control.

## Chunking Pipeline
Chunking is handled by `pdf_chunk_extractor.py`:

```bash
poetry run python pdf_chunk_extractor.py \
  --root corpus/raw \
  --out corpus/chunks/metadata.jsonl \
  --json-out corpus/chunks/metadata.json \
  --size 1200 \
  --overlap 200
```

Key parameters:
- `--size 1200`: each chunk is capped at 1,200 characters.
- `--overlap 200`: consecutive chunks overlap by 200 characters to preserve continuity.
- Slugged `chunk_id` format: `<document-slug>_p<page>_c<index>`.

## Chunk Metadata Schema
Each line in `corpus/chunks/metadata.jsonl` follows:

```json
{
  "chunk_id": "sample_doc_p1_c0",
  "doc_id": "sample_doc.pdf",
  "page": 1,
  "text": "Sample chunk 0 describing the synthetic Artemis mission protocol placeholder paragraph 0.",
  "source_url": null
}
```

Provenance rules:
- `chunk_id` encodes the source PDF slug, page number, and chunk index.
- `doc_id` keeps the original filename for traceability.
- `page` is the 1-based page index inside the PDF.
- `text` is normalized to remove control characters and collapse whitespace.
- `source_url` can capture upstream locations when available.

## Niche Dataset Schema
`poetry run abx dataset build` writes JSONL under `data/` where each record resembles:

```json
{
  "id": "sft-20250101093000-001",
  "question": "Which rocket launches Orion for Artemis II?",
  "answer": "The Space Launch System rocket launches Orion for Artemis II.",
  "context_ids": ["artemis_plan_20200921_p15_c2"],
  "doc_id": "artemis_plan-20200921.pdf",
  "page": 15
}
```

The builder enforces acceptance gates: no empty questions/answers, no control characters, contiguous page coverage, and every `context_id` must map back to a chunk entry.

## Generating the Dataset
1. Ensure chunk metadata is up to date (see **Chunking Pipeline**).
2. Run the Typer command:
   ```bash
   poetry run abx dataset build \
     --chunks corpus/chunks/metadata.jsonl \
     --output data/spaceqa_artemis.jsonl \
     --skip-file data/spaceqa_skip_chunks.txt
   ```
   The command wraps `scripts/generate_spaceqa_sft.py` and writes train/eval splits under `data/`. Adjust options to target the tuned model or include/exclude specific documents.
3. Keep the resulting JSONL files out of git—the `.gitignore` covers `data/*.jsonl` by default.

## Re-extracting a Single PDF
To refresh chunks for one document:
1. Copy the PDF into a temporary directory (e.g., `tmp/orion/OrionOverview.pdf`).
2. Run the extractor with that directory as the root:
   ```bash
   poetry run python pdf_chunk_extractor.py \
     --root tmp/orion \
     --out corpus/chunks/orion_metadata.jsonl \
     --json-out corpus/chunks/orion_metadata.json \
     --size 1200 \
     --overlap 200
   ```
3. Merge the refreshed records into your main metadata (or point the dataset builder at the new file) and remove the temporary folder.

## Gatekeeper Validation
Before fine-tuning, validate the dataset and chunk references:

```bash
poetry run abx dataset gate \
  --dataset data/spaceqa_artemis.jsonl \
  --chunks corpus/chunks/metadata.jsonl
```

The Gatekeeper step wraps `abx.io.validators.validate_niche_samples`, ensuring:
- Sample IDs are unique.
- Questions and answers are non-empty and free of control characters.
- Referenced `context_ids` exist in the chunk metadata.
- Optional skip lists are honored.

## Tracked vs. Ignored Artifacts
- ✅ Tracked: `corpus/chunks/sample_metadata.jsonl`, documentation, configuration.
- 🚫 Ignored: raw PDFs, extracted chunk dumps, dataset JSONL, run logs, checkpoints, caches, `.venv`, and secrets (`.env`, `*.pem`, `*.key`).

Refer back to `README.md` for high-level workflow and stability notes.
