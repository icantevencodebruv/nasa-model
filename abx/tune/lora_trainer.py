"""LoRA fine-tuning on Apple MPS."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from peft import LoraConfig, get_peft_model

from abx.config.schema import TuningConfig
from abx.utils.env import ensure_mps_available


LOG = logging.getLogger(__name__)


@dataclass
class LoraTrainingResult:
    """Summary of a fine-tuning run."""

    checkpoint_dir: Path
    best_val_loss: float
    final_train_loss: float


def _prepare_tokenizer(model_id: str) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
    tokenizer.padding_side = "left"
    return tokenizer


def train_lora(
    base_model_id: str,
    output_dir: Path,
    train_dataset,
    eval_dataset,
    config: TuningConfig,
) -> Tuple[LoraTrainingResult, PreTrainedTokenizerBase]:
    """Run LoRA fine-tuning loop and persist adapter weights."""
    device = ensure_mps_available()
    tokenizer = _prepare_tokenizer(base_model_id)
    if device.type == "mps":
        dtype = torch.float32
    elif device.type == "cpu":
        dtype = torch.float32
    else:
        dtype = torch.float16
    model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype)
    model.resize_token_embeddings(len(tokenizer))

    default_target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "up_proj",
        "down_proj",
        "gate_proj",
    ]
    target_modules = config.target_modules or default_target_modules

    lora_cfg = LoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.to(device)

    train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    eval_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.microbatch_size,
        shuffle=True,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.microbatch_size,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    best_val_loss = float("inf")
    final_train_loss = float("inf")
    patience_counter = 0

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        step_count = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            if torch.isnan(outputs.loss):
                LOG.warning("Encountered NaN loss at epoch %d step %d; skipping batch.", epoch + 1, step)
                optimizer.zero_grad(set_to_none=True)
                continue
            loss = outputs.loss / config.grad_accum_steps
            loss_value = loss.item()
            if math.isnan(loss_value) or math.isinf(loss_value):
                LOG.warning(
                    "Unstable loss value (%.4f) at epoch %d step %d; skipping batch.",
                    loss_value,
                    epoch + 1,
                    step,
                )
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            running_loss += loss_value
            step_count += 1
            if step % config.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        if step_count % config.grad_accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        final_train_loss = running_loss / max(step_count, 1)
        val_loss = _evaluate(model, eval_loader, device)
        LOG.info("Epoch %d train loss %.4f val loss %.4f", epoch + 1, final_train_loss, val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stop_patience:
                LOG.info("Early stopping triggered.")
                break

    output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "mps":
        model.to("cpu")
        try:
            torch.mps.empty_cache()
        except AttributeError:  # pragma: no cover
            pass
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    result = LoraTrainingResult(
        checkpoint_dir=output_dir,
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
    )
    return result, tokenizer


@torch.no_grad()
def _evaluate(model, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        losses.append(outputs.loss.item())
    if not losses:
        return 0.0
    return sum(losses) / len(losses)
