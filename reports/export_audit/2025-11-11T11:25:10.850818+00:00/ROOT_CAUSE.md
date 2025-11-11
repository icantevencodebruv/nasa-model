# Root Cause Analysis: Student Model == Baseline (Δ=0.000)

## Issue Summary

Export audit revealed **100% missing keys (291/291)** when attempting to export the checkpoint from `runs/20251109-195516/training/checkpoints/step_10000.pt` as a Llama-3.1-8B model. The student GGUF is identical to the baseline because the checkpoint was trained using `TinyModel` (a test stub), not the actual Llama-3.1-8B-Instruct base model.

## Diagnostic Evidence

### Checkpoint Analysis
- **Checkpoint type**: `wrong_architecture`
- **Expected keys**: 291 (all Llama-3.1-8B model weights)
- **Matched keys**: 0
- **Missing keys**: 291 (100%)
- **Unexpected keys**: 5

### Unexpected Keys Found
The checkpoint contains keys from `TinyModel` architecture:
- `embed.weight` (from `nn.Embedding`)
- `layer_norm.weight`, `layer_norm.bias` (from `nn.LayerNorm`)
- `classifier.weight`, `classifier.bias` (from `nn.Linear`)

These match the architecture defined in [abx/pipeline/training.py:65-82](../../abx/pipeline/training.py#L65-L82).

### Expected Keys Missing
All standard Llama model components are absent:
- `model.embed_tokens.weight`
- `model.layers.*.self_attn.{q,k,v,o}_proj.weight`
- `model.layers.*.mlp.{gate,up,down}_proj.weight`
- `model.layers.*.{input_layernorm,post_attention_layernorm}.weight`
- `lm_head.weight`

## Root Cause

**The training pipeline does not implement LoRA fine-tuning against Llama-3.1-8B-Instruct.**

Both "tiny" and "full" training modes use `TinyModel` (see [abx/pipeline/training.py:186](../../abx/pipeline/training.py#L186)):

```python
def run_training(
    config: PipelineConfig,
    seed_override: Optional[int],
    mode: Literal["tiny", "full"],
    ...
) -> dict:
    ...
    model = TinyModel(vocab_size=vocab_size).to(device)  # Line 186
    optimizer = torch.optim.Adam(model.parameters(), lr=schedule.lr)
    ...
```

The `TinyModel` is a 128-dimensional test stub with ~100K parameters, not a production model. The existing `abx/tune/lora_trainer.py` module (which correctly implements LoRA fine-tuning) is never invoked by the CLI training commands.

## Impact

1. **Export fails**: The checkpoint cannot be converted to a Llama-compatible GGUF because it contains no Llama weights
2. **Evaluation is meaningless**: The exported "student" model is actually just the baseline model, since the TinyModel checkpoint is incompatible and gets replaced with the baseline during export attempts
3. **All training effort wasted**: 10,000 steps of training produced a tiny test model that cannot be used in production

## Required Fix

### Primary Fix: Integrate LoRA Trainer into CLI

Update [abx/pipeline/training.py](../../abx/pipeline/training.py) or create a new training mode that uses the existing `abx/tune/lora_trainer.py` module:

```python
# Recommended approach: Add a new "lora" training mode
def run_lora_training(
    config: PipelineConfig,
    base_model_id: str,  # e.g., "meta-llama/Meta-Llama-3.1-8B-Instruct"
    seed_override: Optional[int],
    *,
    root: Path | None = None,
    run_dir: Path | None = None,
    cli_argv: Sequence[str] | None = None,
) -> dict:
    """LoRA fine-tuning against a real base model."""
    from abx.tune.lora_trainer import train_lora
    from abx.tune.data_prep import prepare_lora_datasets

    resolved = config.resolve_paths(root)

    # Prepare datasets
    train_dataset, eval_dataset = prepare_lora_datasets(
        train_path=resolved.data_dir / "train.jsonl",
        val_path=resolved.data_dir / "val.jsonl",
        base_model_id=base_model_id,
        max_seq_len=config.schema_cfg.max_seq_len,
    )

    # Run LoRA training
    timestamp = run_label()
    output_dir = run_dir or (resolved.runs_dir / timestamp / "lora_training")
    output_dir.mkdir(parents=True, exist_ok=True)

    result, tokenizer = train_lora(
        base_model_id=base_model_id,
        output_dir=output_dir,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=config.tuning,  # Use TuningConfig from schema
    )

    # Save tokenizer and write manifest
    tokenizer.save_pretrained(output_dir / "checkpoints")
    _write_lora_manifest(output_dir / "manifest.json", base_model_id, result, ...)

    return {"checkpoint_dir": str(output_dir), "best_val_loss": result.best_val_loss}
```

### CLI Integration

Update [cli/main.py](../../cli/main.py) to add a `train lora` subcommand:

```python
@train.command("lora")
@click.option("--base-model", required=True, help="Base HF model ID")
@click.option("--seed", type=int, help="Override random seed")
def train_lora_cmd(base_model: str, seed: Optional[int]):
    """Fine-tune using LoRA adapters against a base model."""
    config = load_pipeline_config()
    run_lora_training(
        config=config,
        base_model_id=base_model,
        seed_override=seed,
    )
```

### Configuration Updates

Ensure `abx.yml` includes LoRA hyperparameters (already present in schema):

```yaml
tuning:
  rank: 8
  alpha: 16
  dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
  # Exclude lm_head for stability
```

### Export Command Update

Once trained with LoRA, export using:

```bash
poetry run python tools/export_to_gguf.py \
  --checkpoint runs/<timestamp>/lora_training/checkpoints \
  --base-hf meta-llama/Meta-Llama-3.1-8B-Instruct \
  --out models/student/finetuned.gguf \
  --quant Q4_K_M \
  --force
```

The hardened exporter will now:
1. Detect LoRA adapters via key patterns
2. Merge adapters with base model before quantization
3. Validate no missing keys exceed 0.5% threshold
4. Write export audit manifest

## Next Steps

1. **Implement fix**: Add LoRA training mode to CLI as described above
2. **Retrain**: Run `abx train lora --base-model meta-llama/Meta-Llama-3.1-8B-Instruct --seed 1337`
3. **Export**: Use hardened exporter with LoRA checkpoint directory
4. **Validate**: Run `tools/check_checkpoint_compat.py` to verify checkpoint compatibility
5. **Evaluate**: Use `scripts/eval_pair.sh` to compare baseline vs student

## Status

- ✅ Checkpoint auditor created ([tools/check_checkpoint_compat.py](../../../tools/check_checkpoint_compat.py))
- ✅ Exporter hardened with guards ([tools/export_to_gguf.py](../../../tools/export_to_gguf.py))
- ✅ Eval automation created ([scripts/eval_pair.sh](../../../scripts/eval_pair.sh))
- ✅ Root cause identified (this document)
- ❌ LoRA training integration pending (requires code changes)
- ❌ Re-training pending (blocked on integration)
- ❌ Re-export pending (blocked on training)
- ❌ Evaluation pending (blocked on export)

## References

- Checkpoint audit report: [compat_report.json](./compat_report.json)
- Training manifest: [runs/20251109-195516/training/manifest.json](../../../runs/20251109-195516/training/manifest.json)
- TinyModel definition: [abx/pipeline/training.py:65-82](../../../abx/pipeline/training.py#L65-L82)
- LoRA trainer (unused): [abx/tune/lora_trainer.py](../../../abx/tune/lora_trainer.py)
