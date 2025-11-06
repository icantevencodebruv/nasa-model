"""Tiny deterministic training loop with offline safeguards."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .config import PipelineConfig
from .dataset_pipeline import audit_dataset, build_dataset
from .io_utils import write_jsonl_atomic, write_text_atomic
from .pdf_pipeline import PipelineError


@dataclass
class TinyBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class TinyDataset(Dataset[TinyBatch]):
    """Simple dataset wrapping token id sequences."""

    def __init__(self, sequences: Sequence[Sequence[int]]):
        if not sequences:
            raise PipelineError("Training data is empty after tokenization.")
        self._sequences = [torch.tensor(seq, dtype=torch.long) for seq in sequences]

    def __len__(self) -> int:
        return len(self._sequences)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self._sequences[index]


def _collate(batch: Sequence[torch.Tensor]) -> TinyBatch:
    padded = pad_sequence(batch, batch_first=True, padding_value=0)
    mask = (padded != 0).long()
    return TinyBatch(input_ids=padded, attention_mask=mask)


class TinyModel(nn.Module):
    """Minimal language-style model to exercise training loop."""

    def __init__(self, vocab_size: int, hidden_size: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embeddings = self.embed(input_ids)
        masked = embeddings * attention_mask.unsqueeze(-1)
        summed = masked.sum(dim=1)
        lengths = attention_mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
        pooled = summed / lengths
        normed = self.layer_norm(pooled)
        logits = self.classifier(normed)
        return logits


def _select_device(config: PipelineConfig) -> Tuple[torch.device, str]:
    mps_backend = getattr(torch.backends, "mps", None)
    if config.trainer.mps_probe and mps_backend is not None and mps_backend.is_available():
        device = torch.device("mps")
        reason = _probe_mps(device, config.trainer.mps_dtype)
        if reason is None:
            return device, "mps"
        return torch.device("cpu"), f"cpu_fallback:{reason}"
    return torch.device("cpu"), "cpu"


def _probe_mps(device: torch.device, dtype: str) -> str | None:
    tensor_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
    watchdog_seconds = 5.0
    try:
        start = time.monotonic()
        data = torch.randn(2, 16, device=device, dtype=tensor_dtype)
        weight = torch.randn(16, 16, device=device, dtype=tensor_dtype)
        for _ in range(20):
            data = data @ weight
            torch.mps.synchronize()  # type: ignore[attr-defined]
            if time.monotonic() - start > watchdog_seconds:
                return "watchdog_timeout"
    except Exception as exc:  # noqa: BLE001
        return f"probe_error:{exc}"
    return None


def run_tiny_training(
    config: PipelineConfig,
    *,
    root: Path | None = None,
    resume: bool = False,
    schema_override: str | None = None,
) -> None:
    """Execute the deterministic tiny training loop."""
    resolved = config.resolve_paths(root)
    random.seed(config.trainer.seed)
    np.random.seed(config.trainer.seed)
    torch.manual_seed(config.trainer.seed)
    build_dataset(config, root=root, schema_type=schema_override)
    audit_dataset(config, root=root)
    train_path = resolved.data_dir / "train.jsonl"
    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line]
    if not train_rows:
        raise PipelineError("Train split is empty; adjust dataset split ratios.")
    token_sequences, vocab_size = _tokenize_rows(train_rows, config.schema_cfg.max_seq_len)
    dataset = TinyDataset(token_sequences)
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        drop_last=False,
        collate_fn=_collate,
        num_workers=config.trainer.dataloader.get("num_workers", 0),
        persistent_workers=config.trainer.dataloader.get("persistent_workers", False),
    )
    device, device_reason = _select_device(config)
    model = TinyModel(vocab_size=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()
    run_dir = resolved.runs_dir / "tiny"
    checkpoints_dir = run_dir / "checkpoints"
    logs_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    state = _restore_state(model, optimizer, run_dir, resume)
    start_step = state.get("step", 0)
    total_steps = config.trainer.tiny_steps
    grad_accum = 8
    global_step = start_step
    loss_history: List[float] = []
    log_records: List[dict] = []
    model.train()
    data_iterator = cycle(loader)
    while global_step < total_steps:
        optimizer.zero_grad()
        accumulated_loss = 0.0
        for _ in range(grad_accum):
            batch = next(data_iterator)
            input_ids = batch.input_ids.to(device)
            attention_mask = batch.attention_mask.to(device)
            logits = model(input_ids, attention_mask)
            targets = input_ids[:, 0]
            loss = criterion(logits, targets)
            if torch.isnan(loss) or torch.isinf(loss):
                raise PipelineError("NaN/Inf encountered during training; aborting without checkpoint.")
            loss.backward()
            accumulated_loss += loss.item()
        optimizer.step()
        global_step += 1
        avg_loss = accumulated_loss / grad_accum
        loss_history.append(avg_loss)
        log_records.append({"step": global_step, "loss": avg_loss})
        if global_step % config.trainer.checkpoint_every == 0:
            _save_checkpoint(model, optimizer, checkpoints_dir, global_step)
    _write_training_logs(logs_dir / "step_log.jsonl", log_records)
    final_loss = loss_history[-1] if loss_history else 0.0
    _write_manifest(run_dir / "run.json", global_step, final_loss, device_reason)


def _tokenize_rows(rows: Sequence[dict], max_seq_len: int) -> Tuple[List[List[int]], int]:
    encoding = _get_encoding()
    sequences: List[List[int]] = []
    vocab_size = encoding.n_vocab
    for row in rows:
        text = " ".join([row.get("question", ""), row.get("context", ""), row.get("answer", "")])
        tokens = encoding.encode(text, disallowed_special=())[:max_seq_len]
        if not tokens:
            tokens = [0]
        sequences.append(tokens)
    return sequences, vocab_size


_ENCODING = None


def _get_encoding():
    global _ENCODING
    if _ENCODING is None:
        import tiktoken

        _ENCODING = tiktoken.get_encoding("gpt2")
    return _ENCODING


def _restore_state(model: nn.Module, optimizer: torch.optim.Optimizer, run_dir: Path, resume: bool) -> dict:
    if not resume:
        return {}
    checkpoint_dir = run_dir / "checkpoints"
    checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))
    if not checkpoints:
        return {}
    latest = checkpoints[-1]
    data = torch.load(latest, map_location="cpu")
    model.load_state_dict(data["model"])
    optimizer.load_state_dict(data["optimizer"])
    return {"step": data.get("step", 0)}


def _save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, directory: Path, step: int) -> None:
    path = directory / f"step_{step:04d}.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, path)


def _write_training_logs(path: Path, records: Iterable[dict]) -> None:
    write_jsonl_atomic(path, records)


def _write_manifest(path: Path, step: int, loss: float, device: str) -> None:
    manifest = {
        "stage": "tiny_training",
        "final_step": step,
        "final_loss": loss,
        "device": device,
    }
    write_text_atomic(path, json.dumps(manifest, indent=2))
