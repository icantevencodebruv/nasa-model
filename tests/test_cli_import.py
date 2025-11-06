from __future__ import annotations

import cli.main as cli_main
import pytest
from typer.testing import CliRunner


@pytest.fixture(autouse=True)
def bypass_mps(monkeypatch):
    """Avoid hard failure on systems without MPS."""
    monkeypatch.setattr(cli_main, "ensure_mps_available", lambda: None)


def _run_app(args: list[str]) -> None:
    runner = CliRunner()
    result = runner.invoke(cli_main.app, args)
    assert result.exit_code == 0, result.stdout


def test_root_help() -> None:
    _run_app(["--help"])


def test_pdf_help() -> None:
    _run_app(["pdf", "ocr", "--help"])
    _run_app(["pdf", "extract", "--help"])
    _run_app(["pdf", "fuse", "--help"])
    _run_app(["pdf", "chunk", "--help"])


def test_dataset_and_train_help() -> None:
    _run_app(["dataset", "build", "--help"])
    _run_app(["dataset", "audit", "--help"])
    _run_app(["train", "tiny", "--help"])


def test_repo_help() -> None:
    _run_app(["repo", "docs", "--help"])
