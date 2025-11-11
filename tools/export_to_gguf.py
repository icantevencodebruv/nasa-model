#!/usr/bin/env python3
"""Deterministic exporter that turns training checkpoints into GGUF artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from abx.pipeline.io_utils import write_text_atomic
from abx.pipeline.utils import capture_cli, git_sha, iso_timestamp, sha256_path


ARCH_FIELDS = ("hidden_size", "n_head", "vocab_size")
QUANT_CHOICES = {"Q4_K_M", "Q5_K_M", "Q8_0"}


class ExportError(Exception):
    """Raised when export preconditions fail."""

    exit_code = 1


class IncompatibleArchitectureError(ExportError):
    exit_code = 2


class TinyCheckpointError(ExportError):
    exit_code = 3


class MissingToolError(ExportError):
    exit_code = 4


@dataclass
class ExportRequest:
    checkpoint: Path
    base_hf: str | None
    base_gguf: Path | None
    output: Path
    log_path: Path
    mode: str  # "merged" | "adapter"
    quant: str | None
    force: bool


@dataclass
class CheckpointMetadata:
    step: int | None
    parameter_count: int
    file_size: int
    sha256: str
    architecture: Dict[str, int | None]


def parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description="Merge a full-finetune checkpoint or LoRA adapter into a llama.cpp GGUF artifact."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to the student checkpoint (.pt/.safetensors or LoRA dir).")
    parser.add_argument("--base-hf", help="Base HF repo ID or local directory used during fine-tuning.")
    parser.add_argument("--base-gguf", help="Path to the baseline GGUF (hash recorded for provenance).")
    output_group = parser.add_mutually_exclusive_group(required=True)
    output_group.add_argument("--out", help="Destination GGUF file for merged student weights.")
    output_group.add_argument("--lora", help="Destination GGUF adapter file (no base merge).")
    parser.add_argument("--quant", choices=sorted(QUANT_CHOICES), help="Optional llama-quantize target for merged exports.")
    parser.add_argument("--log", help="Optional JSON log path (default: <output>.json).")
    parser.add_argument("--force", action="store_true", help="Bypass the ≤100-step checkpoint safeguard.")
    return parser, parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    parser, args = parse_args(argv)
    started_utc = iso_timestamp()
    try:
        request = _resolve_request(args)
        payload = _load_checkpoint_payload(request)
        metadata = _summarize_checkpoint(payload, request.checkpoint)
        if metadata.step is not None and metadata.step <= 100 and not request.force:
            raise TinyCheckpointError(
                f"Checkpoint step {metadata.step} is within the ≤100-step tiny-training guard. "
                "Pass --force to export it intentionally."
            )
        base_meta = _load_base_architecture(request.base_hf) if request.base_hf else {}
        student_meta = metadata.architecture
        if request.mode == "merged" and not request.base_hf:
            raise ExportError("--base-hf is required when exporting merged student weights.")
        if base_meta and student_meta:
            diffs = _compare_architecture(base_meta, student_meta)
            if diffs:
                raise IncompatibleArchitectureError(f"Incompatible architecture: {json.dumps(diffs)}")
        if request.mode == "merged":
            tools = _export_merged(request, payload, metadata)
        else:
            tools = _export_lora(request)
        _write_log(request, metadata, base_meta, student_meta, tools, started_utc)
        print(f"[export] wrote {request.mode} GGUF to {request.output} (log: {request.log_path})")
        return 0
    except ExportError as exc:
        print(f"[export] error: {exc}", file=sys.stderr)
        return exc.exit_code


def _resolve_request(args: argparse.Namespace) -> ExportRequest:
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.exists():
        raise ExportError(f"Checkpoint not found at {checkpoint}")
    output_arg = args.out or args.lora
    output = Path(output_arg).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log).expanduser().resolve() if args.log else output.with_suffix(output.suffix + ".json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    base_hf = args.base_hf
    base_gguf = Path(args.base_gguf).expanduser().resolve() if args.base_gguf else None
    if base_gguf and not base_gguf.exists():
        raise ExportError(f"Base GGUF not found at {base_gguf}")
    if args.out and args.lora:
        raise ExportError("Specify either --out or --lora, not both.")
    mode = "merged" if args.out else "adapter"
    if mode == "adapter" and args.quant:
        raise ExportError("--quant is only supported for merged exports.")
    if args.quant and args.quant not in QUANT_CHOICES:
        raise ExportError(f"Unsupported quantization target '{args.quant}'.")
    return ExportRequest(
        checkpoint=checkpoint,
        base_hf=base_hf,
        base_gguf=base_gguf,
        output=output,
        log_path=log_path,
        mode=mode,
        quant=args.quant,
        force=bool(args.force),
    )


def _load_checkpoint_payload(request: ExportRequest) -> dict[str, Any]:
    if request.mode == "adapter" and request.checkpoint.is_dir():
        # LoRA adapters are handled directly by convert_lora_to_gguf.py; no payload needed.
        return {}
    suffix = request.checkpoint.suffix.lower()
    if suffix == ".safetensors":
        state = load_file(str(request.checkpoint), device="cpu")
        return {"model": state}
    if suffix not in {".pt", ".bin"}:
        raise ExportError(f"Unsupported checkpoint format '{suffix}'. Expected .pt or .safetensors.")
    try:
        return torch.load(request.checkpoint, map_location="cpu")  # type: ignore[no-untyped-call]
    except Exception as exc:  # noqa: BLE001
        raise ExportError(f"Failed to load checkpoint {request.checkpoint}: {exc}") from exc


def _summarize_checkpoint(payload: dict[str, Any], path: Path) -> CheckpointMetadata:
    file_size = _path_size(path)
    sha_value = _hash_path(path)
    step = _resolve_step(path, payload)
    if path.is_dir():
        return CheckpointMetadata(
            step=step,
            parameter_count=0,
            file_size=file_size,
            sha256=sha_value,
            architecture={},
        )
    state = _extract_state_dict(payload)
    parameter_count = sum(int(t.numel()) for t in state.values())
    arch = _infer_architecture(payload, state)
    return CheckpointMetadata(step=step, parameter_count=parameter_count, file_size=file_size, sha256=sha_value, architecture=arch)


def _extract_state_dict(payload: dict[str, Any]) -> Mapping[str, torch.Tensor]:
    for key in ("model", "state_dict", "module"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            return candidate  # type: ignore[return-value]
    raise ExportError("Checkpoint does not contain a model state_dict.")


def _resolve_step(path: Path, payload: Mapping[str, Any]) -> int | None:
    if "step" in payload and isinstance(payload["step"], int):
        return payload["step"]
    trainer_state = payload.get("trainer_state")
    if isinstance(trainer_state, Mapping) and isinstance(trainer_state.get("step"), int):
        return trainer_state["step"]
    stem = path.stem
    for token in stem.replace("-", "_").split("_"):
        if token.isdigit():
            return int(token)
    return None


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
    if hidden_size is None or vocab_size is None:
        tensor = _first_tensor(state, ["model.embed_tokens.weight", "transformer.wte.weight", "tok_embeddings.weight"])
        if tensor is not None and tensor.ndim == 2:
            vocab_size = vocab_size or int(tensor.shape[0])
            hidden_size = hidden_size or int(tensor.shape[1])
    return {"hidden_size": hidden_size, "n_head": n_head, "vocab_size": vocab_size}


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


def _load_base_architecture(base_hf: str | None) -> Dict[str, int | None]:
    if not base_hf:
        return {}
    config = AutoConfig.from_pretrained(base_hf)
    return {
        "hidden_size": getattr(config, "hidden_size", getattr(config, "n_embd", None)),
        "n_head": getattr(config, "num_attention_heads", getattr(config, "n_head", None)),
        "vocab_size": getattr(config, "vocab_size", getattr(config, "n_vocab", None)),
    }


def _compare_architecture(base: Mapping[str, int | None], student: Mapping[str, int | None]) -> Dict[str, Dict[str, int]]:
    diffs: Dict[str, Dict[str, int]] = {}
    for field in ARCH_FIELDS:
        base_val = base.get(field)
        student_val = student.get(field)
        if base_val is None or student_val is None:
            continue
        if int(base_val) != int(student_val):
            diffs[field] = {"base": int(base_val), "student": int(student_val)}
    return diffs


def _export_merged(request: ExportRequest, payload: dict[str, Any], metadata: CheckpointMetadata) -> Dict[str, str]:
    convert_script = _discover_tool(["convert-hf-to-gguf.py", "convert_hf_to_gguf.py"])
    quantize_bin = _discover_quantize_binary() if request.quant else None
    state = _extract_state_dict(payload)

    # Detect if this is a LoRA checkpoint
    is_lora = _is_lora_checkpoint(state)

    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="gguf_export") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        base_config = AutoConfig.from_pretrained(request.base_hf)  # type: ignore[arg-type]
        model = AutoModelForCausalLM.from_config(base_config)
        missing, unexpected = model.load_state_dict(state, strict=False)

        # Calculate missing keys ratio and fail fast if too high
        total_expected = len(model.state_dict())
        missing_count = len(missing)
        unexpected_count = len(unexpected)
        missing_ratio = missing_count / total_expected if total_expected > 0 else 0.0

        if missing:
            print(f"[export] warning: {missing_count} missing keys when loading checkpoint ({100*missing_ratio:.1f}%).", file=sys.stderr)
        if unexpected:
            print(f"[export] warning: {unexpected_count} unexpected keys when loading checkpoint.", file=sys.stderr)

        # Fail-fast guard: if missing keys > 0.5%, exit with error
        if missing_ratio > 0.005:
            _write_export_audit(request, missing, unexpected, is_lora, missing_ratio, "FAILED")
            root_cause = _diagnose_missing_keys_root_cause(missing, unexpected, is_lora, metadata)
            raise ExportError(
                f"CHECKPOINT INCOMPATIBILITY DETECTED:\n"
                f"  Missing keys: {missing_count}/{total_expected} ({100*missing_ratio:.1f}%)\n"
                f"  Unexpected keys: {unexpected_count}\n"
                f"  Suspected cause: {root_cause}\n\n"
                f"  Checkpoint may have been trained against wrong base model or is a LoRA adapter.\n"
                f"  Run: poetry run python tools/check_checkpoint_compat.py --checkpoint {request.checkpoint} --base-hf {request.base_hf}\n"
                f"  for detailed diagnostic report."
            )
        model.save_pretrained(tmp_dir)
        tokenizer = AutoTokenizer.from_pretrained(request.base_hf)  # type: ignore[arg-type]
        tokenizer.save_pretrained(tmp_dir)
        intermediate = tmp_dir / "student.gguf"
        convert_cmd = [
            sys.executable,
            str(convert_script),
            str(tmp_dir),
            "--outfile",
            str(intermediate),
            "--outtype",
            "f16",
        ]
        _run(convert_cmd, "convert-hf-to-gguf")
        if request.quant:
            quant_cmd = [
                str(quantize_bin),
                str(intermediate),
                str(request.output),
                request.quant,
            ]
            _run(quant_cmd, "llama-quantize")
        else:
            shutil.move(str(intermediate), request.output)
    duration = time.perf_counter() - start
    os.utime(request.output, None)

    # Write successful export audit
    _write_export_audit(request, missing, unexpected, is_lora, missing_ratio, "SUCCESS")

    return {
        "convert_script": str(convert_script),
        "quantize_binary": str(quantize_bin) if quantize_bin else "",
        "duration_seconds": f"{duration:.3f}",
        "mode": "merged",
        "missing_keys_count": missing_count,
        "unexpected_keys_count": unexpected_count,
        "missing_ratio": f"{missing_ratio:.4f}",
        "checkpoint_type": "lora" if is_lora else "full_weights",
    }


def _export_lora(request: ExportRequest) -> Dict[str, str]:
    convert_script = _discover_tool(["convert-lora-to-gguf.py", "convert_lora_to_gguf.py"])
    lora_path = request.checkpoint
    if not lora_path.is_dir():
        raise ExportError(f"--lora expects a directory checkpoint; received {lora_path}")
    cmd = [
        sys.executable,
        str(convert_script),
        str(lora_path),
        "--outfile",
        str(request.output),
        "--outtype",
        "f16",
    ]
    base_hf = request.base_hf
    if base_hf:
        if Path(base_hf).expanduser().resolve().exists():
            cmd.extend(["--base", str(Path(base_hf).expanduser().resolve())])
        else:
            cmd.extend(["--base-model-id", base_hf])
    _run(cmd, "convert-lora-to-gguf")
    return {
        "convert_script": str(convert_script),
        "quantize_binary": "",
        "duration_seconds": "0.0",
        "mode": "adapter",
    }


def _discover_tool(names: Sequence[str]) -> Path:
    candidates = _candidate_roots()
    for root in candidates:
        for name in names:
            path = (root / name).resolve()
            if path.exists():
                return path
    raise MissingToolError(
        f"Unable to find {' or '.join(names)} under LLAMA_CPP_HOME/LLAMA_CPP_BIN. "
        "Set LLAMA_CPP_HOME to the llama.cpp checkout."
    )


def _discover_quantize_binary() -> Path:
    env_override = os.environ.get("LLAMA_QUANTIZE_BIN")
    if env_override:
        candidate = Path(env_override).expanduser().resolve()
        if candidate.exists():
            return candidate
    binary = os.environ.get("LLAMA_CPP_BIN")
    if binary:
        base = Path(binary).expanduser().resolve().parent
        for name in ("llama-quantize", "llama_quantize"):
            path = (base / name).resolve()
            if path.exists():
                return path
    which = shutil.which("llama-quantize")
    if which:
        return Path(which).resolve()
    candidates = _candidate_roots()
    for root in candidates:
        for name in ("llama-quantize", "llama_quantize"):
            path = (root / name).resolve()
            if path.exists():
                return path
    raise MissingToolError("llama-quantize binary not found; set LLAMA_QUANTIZE_BIN or LLAMA_CPP_HOME.")


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    env_home = os.environ.get("LLAMA_CPP_HOME")
    if env_home:
        roots.append(Path(env_home).expanduser().resolve())
    bin_path = os.environ.get("LLAMA_CPP_BIN")
    if bin_path:
        binary = Path(bin_path).expanduser().resolve()
        roots.extend([binary.parent, binary.parent.parent, binary.parent.parent.parent])
    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("llama.cpp", "models/llama.cpp", "vendor/llama.cpp"):
        candidate = (repo_root / rel).resolve()
        roots.append(candidate)
    roots.append(repo_root)
    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        deduped.append(root)
    return deduped


def _run(cmd: Sequence[str], label: str) -> None:
    try:
        subprocess.run(cmd, check=True)  # noqa: S603, S607
    except FileNotFoundError as exc:  # pragma: no cover - subprocess resolution failure
        raise MissingToolError(f"{label} missing: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise ExportError(f"{label} failed with exit code {exc.returncode}") from exc


def _write_log(
    request: ExportRequest,
    metadata: CheckpointMetadata,
    base_arch: Mapping[str, int | None],
    student_arch: Mapping[str, int | None],
    tooling: Mapping[str, str],
    started_utc: str,
) -> None:
    summary = {
        "timestamp_utc": iso_timestamp(),
        "started_utc": started_utc,
        "mode": request.mode,
        "cli_argv": capture_cli(sys.argv),
        "git_sha": git_sha(),
        "inputs": {
            "checkpoint": str(request.checkpoint),
            "checkpoint_sha256": metadata.sha256,
            "base_hf": request.base_hf,
            "base_gguf": str(request.base_gguf) if request.base_gguf else None,
            "base_gguf_sha256": sha256_path(request.base_gguf) if request.base_gguf else None,
        },
        "output": {
            "path": str(request.output),
            "sha256": sha256_path(request.output),
            "bytes": request.output.stat().st_size if request.output.exists() else 0,
            "quantization": request.quant or "f16",
        },
        "checkpoint": {
            "step": metadata.step,
            "parameter_count": metadata.parameter_count,
            "bytes": metadata.file_size,
        },
        "architecture": {
            "base": dict(base_arch),
            "student": dict(student_arch),
        },
        "tools": dict(tooling),
    }
    write_text_atomic(request.log_path, json.dumps(summary, indent=2))


def _path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def _hash_path(path: Path) -> str:
    if path.is_file():
        return sha256_path(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.relative_to(path).as_posix().encode("utf-8"))
            with child.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8192), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def _is_lora_checkpoint(state_dict: Mapping[str, torch.Tensor]) -> bool:
    """Detect if checkpoint contains LoRA adapters based on key patterns."""
    lora_patterns = [".lora_A.", ".lora_B.", "lora_A.default", "lora_B.default"]
    lora_keys = [k for k in state_dict.keys() if any(pattern in k for pattern in lora_patterns)]
    return len(lora_keys) > 0


def _diagnose_missing_keys_root_cause(
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
    is_lora: bool,
    metadata: CheckpointMetadata,
) -> str:
    """Diagnose the root cause of missing keys."""
    if is_lora:
        return (
            "Checkpoint contains LoRA adapters but was exported in merged mode. "
            "LoRA adapters must be merged with base model before export."
        )

    if metadata.step is not None and metadata.step <= 100:
        return (
            "Checkpoint from early training (≤100 steps) - likely a test stub or wrong base model. "
            "Verify training configuration targets correct base model."
        )

    # Check parameter count to detect TinyModel
    if metadata.parameter_count < 10_000_000:  # Less than 10M params
        return (
            f"Checkpoint has only {metadata.parameter_count:,} parameters (< 10M). "
            "This appears to be a test stub (TinyModel). Training must target the full base model."
        )

    # Check if architecture differs
    hidden_size = metadata.architecture.get("hidden_size")
    vocab_size = metadata.architecture.get("vocab_size")
    if hidden_size and hidden_size != 4096:  # Llama-3.1-8B has hidden_size=4096
        return f"Architecture mismatch: checkpoint has hidden_size={hidden_size}, expected 4096 for Llama-3.1-8B."

    return (
        "Checkpoint trained against different base model architecture. "
        "Update abx/tune/lora_trainer.py to use meta-llama/Meta-Llama-3.1-8B-Instruct as base_model."
    )


def _write_export_audit(
    request: ExportRequest,
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
    is_lora: bool,
    missing_ratio: float,
    status: str,
) -> None:
    """Write export audit manifest to reports/export_audit/<timestamp>/."""
    timestamp = iso_timestamp()
    audit_dir = Path(f"reports/export_audit/{timestamp}")
    audit_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "timestamp": timestamp,
        "status": status,
        "checkpoint": str(request.checkpoint),
        "base_hf": request.base_hf,
        "output": str(request.output),
        "mode": request.mode,
        "quantization": request.quant or "f16",
        "checkpoint_type": "lora" if is_lora else "full_weights",
        "compatibility": {
            "missing_keys_count": len(missing_keys),
            "unexpected_keys_count": len(unexpected_keys),
            "missing_ratio": round(missing_ratio, 4),
        },
        "sample_missing_keys": sorted(missing_keys)[:20],
        "sample_unexpected_keys": sorted(unexpected_keys)[:20],
    }

    manifest_path = audit_dir / "export_manifest.json"
    write_text_atomic(manifest_path, json.dumps(manifest, indent=2))
    print(f"[export] Audit manifest written to {manifest_path}")


if __name__ == "__main__":
    raise SystemExit(main())
