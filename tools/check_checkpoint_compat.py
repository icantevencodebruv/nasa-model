#!/usr/bin/env python3
"""Checkpoint compatibility auditor for verifying checkpoint architecture against base models."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import torch
from transformers import AutoConfig

from abx.pipeline.io_utils import write_text_atomic
from abx.pipeline.utils import iso_timestamp


LLAMA_3_8B_EXPECTED_KEYS = {
    # Embedding layers
    "model.embed_tokens.weight",
    # Layer norm
    "model.norm.weight",
    # LM head
    "lm_head.weight",
}

# Expected layer patterns for 32-layer Llama-3.1-8B
LLAMA_LAYER_PATTERNS = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
]

LORA_SUFFIXES = [".lora_A.weight", ".lora_B.weight", ".lora_A.default.weight", ".lora_B.default.weight"]


@dataclass
class CompatibilityReport:
    checkpoint_type: str  # "full_weights" | "lora_adapters" | "wrong_architecture" | "test_stub"
    matched_keys: int
    missing_keys: int
    unexpected_keys: int
    total_expected: int
    missing_ratio: float
    sample_missing: list[str]
    sample_unexpected: list[str]
    recommendation: str
    base_architecture: Dict[str, int | None]
    checkpoint_architecture: Dict[str, int | None]
    timestamp: str


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit checkpoint compatibility against expected base model architecture."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to checkpoint file (.pt, .bin, .safetensors)",
    )
    parser.add_argument(
        "--base-hf",
        required=True,
        help="Base HuggingFace model ID (e.g., meta-llama/Meta-Llama-3.1-8B-Instruct)",
    )
    parser.add_argument(
        "--output",
        help="Output path for compatibility report JSON (default: reports/export_audit/<timestamp>/compat_report.json)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True, warn_only=True)

    args = parse_args(argv)
    timestamp = iso_timestamp()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        print(f"[audit] error: checkpoint not found at {checkpoint_path}", file=sys.stderr)
        return 1

    # Load checkpoint
    print(f"[audit] loading checkpoint from {checkpoint_path}")
    try:
        payload = _load_checkpoint(checkpoint_path)
        state_dict = _extract_state_dict(payload)
    except Exception as exc:
        print(f"[audit] error loading checkpoint: {exc}", file=sys.stderr)
        return 1

    # Load base architecture
    print(f"[audit] loading base architecture from {args.base_hf}")
    try:
        base_arch = _load_base_architecture(args.base_hf)
    except Exception as exc:
        print(f"[audit] error loading base architecture: {exc}", file=sys.stderr)
        return 1

    # Infer checkpoint architecture
    checkpoint_arch = _infer_architecture(payload, state_dict)

    # Build expected key set
    expected_keys = _build_expected_keys(base_arch)

    # Compare keys
    checkpoint_keys = set(state_dict.keys())
    matched_keys = checkpoint_keys & expected_keys
    missing_keys = expected_keys - checkpoint_keys
    unexpected_keys = checkpoint_keys - expected_keys

    # Detect checkpoint type
    checkpoint_type = _detect_checkpoint_type(state_dict, missing_keys, unexpected_keys)

    # Calculate metrics
    total_expected = len(expected_keys)
    matched_count = len(matched_keys)
    missing_count = len(missing_keys)
    unexpected_count = len(unexpected_keys)
    missing_ratio = missing_count / total_expected if total_expected > 0 else 0.0

    # Sample keys for report
    sample_missing = sorted(missing_keys)[:10]
    sample_unexpected = sorted(unexpected_keys)[:10]

    # Generate recommendation
    recommendation = _generate_recommendation(
        checkpoint_type, missing_ratio, missing_count, base_arch, checkpoint_arch
    )

    # Create report
    report = CompatibilityReport(
        checkpoint_type=checkpoint_type,
        matched_keys=matched_count,
        missing_keys=missing_count,
        unexpected_keys=unexpected_count,
        total_expected=total_expected,
        missing_ratio=missing_ratio,
        sample_missing=sample_missing,
        sample_unexpected=sample_unexpected,
        recommendation=recommendation,
        base_architecture=base_arch,
        checkpoint_architecture=checkpoint_arch,
        timestamp=timestamp,
    )

    # Write report
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        output_path = Path(f"reports/export_audit/{timestamp}/compat_report.json")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dict = _report_to_dict(report)
    write_text_atomic(output_path, json.dumps(report_dict, indent=2))

    # Print summary
    print(f"\n[audit] Compatibility Report")
    print(f"  Checkpoint type: {checkpoint_type}")
    print(f"  Matched keys: {matched_count}/{total_expected} ({100 * matched_count / total_expected:.1f}%)")
    print(f"  Missing keys: {missing_count} ({100 * missing_ratio:.1f}%)")
    print(f"  Unexpected keys: {unexpected_count}")
    print(f"\n  Recommendation: {recommendation}")
    print(f"\n[audit] Full report written to {output_path}")

    # Exit with non-zero if missing keys exceed threshold
    if missing_ratio > 0.005:  # 0.5% threshold
        print(f"\n[audit] FAIL: Missing keys ratio {100 * missing_ratio:.2f}% exceeds 0.5% threshold", file=sys.stderr)
        return 2

    print(f"\n[audit] PASS: Checkpoint compatible with {args.base_hf}")
    return 0


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
        return {"model": state}
    if suffix in {".pt", ".bin"}:
        return torch.load(path, map_location="cpu")
    raise ValueError(f"Unsupported checkpoint format: {suffix}")


def _extract_state_dict(payload: Dict[str, Any]) -> Mapping[str, torch.Tensor]:
    for key in ("model", "state_dict", "module"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            return candidate
    # If no nested state_dict, assume payload itself is the state_dict
    if all(isinstance(v, torch.Tensor) for v in payload.values()):
        return payload
    raise ValueError("Cannot find state_dict in checkpoint payload")


def _infer_architecture(payload: Mapping[str, Any], state: Mapping[str, torch.Tensor]) -> Dict[str, int | None]:
    config = {}
    for key in ("config", "model_cfg", "model_args"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            config = dict(candidate)
            break

    hidden_size = _first_int(config, ("hidden_size", "n_embd", "dim"))
    n_head = _first_int(config, ("num_attention_heads", "n_head"))
    vocab_size = _first_int(config, ("vocab_size", "n_vocab"))
    num_layers = _first_int(config, ("num_hidden_layers", "n_layer", "n_layers"))

    # Infer from embedding tensor if not in config
    if hidden_size is None or vocab_size is None:
        tensor = _first_tensor(state, ["model.embed_tokens.weight", "transformer.wte.weight", "tok_embeddings.weight"])
        if tensor is not None and tensor.ndim == 2:
            vocab_size = vocab_size or int(tensor.shape[0])
            hidden_size = hidden_size or int(tensor.shape[1])

    # Infer num_layers from keys
    if num_layers is None:
        num_layers = _infer_num_layers(state)

    return {
        "hidden_size": hidden_size,
        "n_head": n_head,
        "vocab_size": vocab_size,
        "num_layers": num_layers,
    }


def _first_int(config: Mapping[str, Any], keys: Sequence[str]) -> int | None:
    for key in keys:
        value = config.get(key)
        if isinstance(value, int):
            return value
    return None


def _first_tensor(state: Mapping[str, torch.Tensor], keys: Sequence[str]) -> torch.Tensor | None:
    for key in keys:
        tensor = state.get(key)
        if tensor is not None:
            return tensor
    return None


def _infer_num_layers(state: Mapping[str, torch.Tensor]) -> int | None:
    layer_indices = set()
    for key in state.keys():
        if "model.layers." in key:
            parts = key.split(".")
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                        layer_indices.add(layer_idx)
                    except ValueError:
                        pass
    if layer_indices:
        return max(layer_indices) + 1
    return None


def _load_base_architecture(base_hf: str) -> Dict[str, int | None]:
    config = AutoConfig.from_pretrained(base_hf)
    return {
        "hidden_size": getattr(config, "hidden_size", None),
        "n_head": getattr(config, "num_attention_heads", None),
        "vocab_size": getattr(config, "vocab_size", None),
        "num_layers": getattr(config, "num_hidden_layers", None),
    }


def _build_expected_keys(base_arch: Dict[str, int | None]) -> set[str]:
    expected = set(LLAMA_3_8B_EXPECTED_KEYS)
    num_layers = base_arch.get("num_layers", 32)
    if num_layers is None:
        num_layers = 32  # Default for Llama-3.1-8B

    for layer_idx in range(num_layers):
        for pattern in LLAMA_LAYER_PATTERNS:
            key = f"model.layers.{layer_idx}.{pattern}"
            expected.add(key)

    return expected


def _detect_checkpoint_type(
    state_dict: Mapping[str, torch.Tensor],
    missing_keys: set[str],
    unexpected_keys: set[str],
) -> str:
    keys = set(state_dict.keys())

    # Check if it's LoRA adapters
    lora_keys = [k for k in keys if any(k.endswith(suffix) for suffix in LORA_SUFFIXES)]
    if lora_keys:
        return "lora_adapters"

    # Check if it's a test stub (very small model)
    total_params = sum(t.numel() for t in state_dict.values())
    if total_params < 10_000_000:  # Less than 10M params
        return "test_stub"

    # Check if missing critical base keys
    if "model.embed_tokens.weight" not in keys:
        return "wrong_architecture"

    # Check missing ratio
    if len(missing_keys) > len(keys) * 0.5:
        return "wrong_architecture"

    return "full_weights"


def _generate_recommendation(
    checkpoint_type: str,
    missing_ratio: float,
    missing_count: int,
    base_arch: Dict[str, int | None],
    checkpoint_arch: Dict[str, int | None],
) -> str:
    if checkpoint_type == "lora_adapters":
        return (
            "Checkpoint contains LoRA adapters. Use the exporter with --base-hf to merge adapters "
            "with the base model before quantization."
        )

    if checkpoint_type == "test_stub":
        return (
            "Checkpoint appears to be a test stub (< 10M parameters). "
            "This is not suitable for production export. Retrain against the correct base model."
        )

    if checkpoint_type == "wrong_architecture":
        arch_mismatch = []
        for field in ("hidden_size", "vocab_size", "num_layers"):
            base_val = base_arch.get(field)
            ckpt_val = checkpoint_arch.get(field)
            if base_val and ckpt_val and base_val != ckpt_val:
                arch_mismatch.append(f"{field}: base={base_val}, checkpoint={ckpt_val}")

        if arch_mismatch:
            return (
                f"Architecture mismatch detected: {'; '.join(arch_mismatch)}. "
                "Checkpoint was trained against a different base model. "
                "Update training configuration to use the correct base model."
            )

        return (
            f"Checkpoint has {missing_count} missing keys ({100 * missing_ratio:.1f}%). "
            "This suggests training against wrong base model or corrupted checkpoint. "
            "Update abx/tune/lora_trainer.py to target the correct base model with proper LoRA modules."
        )

    if missing_ratio > 0.005:
        return (
            f"Checkpoint has {missing_count} missing keys ({100 * missing_ratio:.1f}%). "
            "Verify that the checkpoint was trained against the correct base model."
        )

    return "Checkpoint is compatible with the base model architecture."


def _report_to_dict(report: CompatibilityReport) -> Dict[str, Any]:
    return {
        "timestamp": report.timestamp,
        "checkpoint_type": report.checkpoint_type,
        "compatibility": {
            "matched_keys": report.matched_keys,
            "missing_keys": report.missing_keys,
            "unexpected_keys": report.unexpected_keys,
            "total_expected": report.total_expected,
            "missing_ratio": round(report.missing_ratio, 4),
        },
        "sample_missing_keys": report.sample_missing,
        "sample_unexpected_keys": report.sample_unexpected,
        "architecture": {
            "base": report.base_architecture,
            "checkpoint": report.checkpoint_architecture,
        },
        "recommendation": report.recommendation,
    }


if __name__ == "__main__":
    raise SystemExit(main())
