"""Integration test for LoRA training command."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def test_lora_command_validates_dataset_missing(tmp_path, monkeypatch):
    """Ensure abx train lora rejects missing datasets."""
    from typer.testing import CliRunner
    from cli.main import app

    # Create a temporary datasets.yaml
    config_path = tmp_path / "datasets.yaml"
    config_path.write_text(
        """
paths:
  data_dir: data
schema:
  max_seq_len: 2048
tuning:
  base_model: Qwen/Qwen2.5-1.5B-Instruct
"""
    )

    # Point CLI to temporary config
    runner = CliRunner()
    result = runner.invoke(app, ["--pipeline-config", str(config_path), "train", "lora"])

    # Should fail because train.jsonl and val.jsonl don't exist
    assert result.exit_code == 1
    assert "Distilled dataset not found" in result.stdout


def test_lora_command_validates_undistilled_rows(tmp_path, monkeypatch):
    """Ensure abx train lora rejects undistilled datasets."""
    from typer.testing import CliRunner
    from cli.main import app

    # Create temporary directory structure
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Write incomplete dataset (missing distill_status)
    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"

    train_data = [
        {"input_text": "Context 1", "target_text": "Answer 1", "distill_status": "ok"},
        {"input_text": "Context 2", "target_text": "Answer 2", "distill_status": "pending"},
    ]
    val_data = [{"input_text": "Val context", "target_text": "Val answer", "distill_status": "ok"}]

    with train_path.open("w") as f:
        for row in train_data:
            f.write(json.dumps(row) + "\n")

    with val_path.open("w") as f:
        for row in val_data:
            f.write(json.dumps(row) + "\n")

    config_path = tmp_path / "datasets.yaml"
    config_path.write_text(
        f"""
paths:
  data_dir: {data_dir}
schema:
  max_seq_len: 2048
tuning:
  base_model: Qwen/Qwen2.5-1.5B-Instruct
"""
    )

    runner = CliRunner()
    result = runner.invoke(app, ["--pipeline-config", str(config_path), "train", "lora"])

    # Should fail because one row is not distilled
    assert result.exit_code == 1
    assert "1 rows not distilled" in result.stdout


@patch("cli.main.prepare_lora_datasets")
@patch("cli.main.train_lora")
def test_lora_command_creates_checkpoint(mock_train_lora, mock_prepare_datasets, tmp_path, monkeypatch):
    """Ensure training produces valid checkpoint structure."""
    from typer.testing import CliRunner
    from cli.main import app
    from dataclasses import dataclass

    # Setup mock return values
    @dataclass
    class TrainResult:
        best_val_loss: float
        final_train_loss: float

    mock_train_lora.return_value = (
        TrainResult(best_val_loss=1.23, final_train_loss=1.45),
        MagicMock(),  # tokenizer
    )
    mock_prepare_datasets.return_value = (MagicMock(), MagicMock())

    # Create complete dataset
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"

    train_data = [{"input_text": "Context 1", "target_text": "Answer 1", "distill_status": "ok"}]
    val_data = [{"input_text": "Val context", "target_text": "Val answer", "distill_status": "ok"}]

    with train_path.open("w") as f:
        for row in train_data:
            f.write(json.dumps(row) + "\n")

    with val_path.open("w") as f:
        for row in val_data:
            f.write(json.dumps(row) + "\n")

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    config_path = tmp_path / "datasets.yaml"
    config_path.write_text(
        f"""
paths:
  data_dir: {data_dir}
  runs_dir: {runs_dir}
schema:
  max_seq_len: 2048
tuning:
  base_model: Qwen/Qwen2.5-1.5B-Instruct
  rank: 8
  alpha: 16
  dropout: 0.05
  target_modules:
    - q_proj
  lr: 5.0e-05
"""
    )

    runner = CliRunner()

    # Mock the export confirmation to skip it
    with patch("cli.main.typer.confirm", return_value=False):
        result = runner.invoke(app, ["--pipeline-config", str(config_path), "train", "lora"])

    # Should succeed
    assert result.exit_code == 0
    assert "Training complete" in result.stdout

    # Verify manifest was created
    manifest_files = list(runs_dir.glob("*/lora_training/manifest.json"))
    assert len(manifest_files) == 1

    manifest = json.loads(manifest_files[0].read_text())
    assert manifest["stage"] == "lora_training"
    assert manifest["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert manifest["best_val_loss"] == 1.23
    assert manifest["final_train_loss"] == 1.45
    assert manifest["tuning_config"]["rank"] == 8
    assert manifest["dataset"]["train_samples"] == 1
    assert manifest["dataset"]["val_samples"] == 1


def test_lora_command_no_base_model(tmp_path):
    """Ensure command fails if no base model specified."""
    from typer.testing import CliRunner
    from cli.main import app

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"

    train_data = [{"input_text": "Context 1", "target_text": "Answer 1", "distill_status": "ok"}]
    val_data = [{"input_text": "Val context", "target_text": "Val answer", "distill_status": "ok"}]

    with train_path.open("w") as f:
        for row in train_data:
            f.write(json.dumps(row) + "\n")

    with val_path.open("w") as f:
        for row in val_data:
            f.write(json.dumps(row) + "\n")

    config_path = tmp_path / "datasets.yaml"
    config_path.write_text(
        f"""
paths:
  data_dir: {data_dir}
schema:
  max_seq_len: 2048
tuning:
  base_model: ""
"""
    )

    runner = CliRunner()
    result = runner.invoke(app, ["--pipeline-config", str(config_path), "train", "lora"])

    assert result.exit_code == 1
    assert "No base model specified" in result.stdout
