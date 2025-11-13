"""Typer CLI for the SpaceQA Artemis ABX suite."""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, TypeVar

import click
import typer
import yaml
from rich import print as rprint
from typer.core import TyperOption

from abx.config.io import (
    get_config_value,
    load_yaml_file,
    set_config_value,
    write_yaml_atomic,
)
from abx.config.schema import (
    AbxConfig,
    BaseModelConfig,
    Paths,
    deep_merge_dicts,
    load_config,
    load_yaml_config,
    save_yaml_config,
)
from abx.eval.compare import ComparisonSummary, compare_runs
from abx.eval.pipeline import run_evaluations
from abx.eval.types import EvalRunArtifacts
from abx.io.datasets import load_chunk_metadata, load_niche_dataset
from abx.io.validators import validate_niche_samples
from abx.io.sinks import save_manifest, serialize_payload, write_csv, write_json, write_jsonl
from abx.models.hf_local_adapter import HFLocalAdapter
from abx.models.interfaces import ModelInterface
from abx.models.vllm_adapter import VLLMAdapter
from abx.pipeline import (
    audit_dataset as pipeline_audit_dataset,
    build_dataset as pipeline_build_dataset,
    chunk_fused_corpus,
    run_distill as pipeline_run_distill,
    extract_native_channel,
    extract_ocr_channel,
    fuse_channels,
    load_pipeline_config as load_dataset_pipeline_config,
    ocr_sandwich_pdfs,
    compare_evals as pipeline_compare_evals,
    run_eval as pipeline_run_eval,
    run_training,
    run_tiny_training,
    teacher_dry_run as pipeline_teacher_dry_run,
)
from abx.pipeline.dataset_tools import backfill_context_ids
from abx.pipeline.pdf_pipeline import PipelineError as PipelineStageError
from abx.pipeline.docs import update_repo_docs
from abx.report.figures import (
    plot_comparison_deltas,
    plot_general_accuracy,
    plot_spaceqa_metrics,
)
from abx.report.render import build_comparison_report, build_eval_report
from abx.tune.data_prep import prepare_lora_datasets
from abx.tune.lora_trainer import train_lora
from abx.teacher.runner import build_teacher_engine
from abx.utils.env import ensure_mps_available
from abx.utils.logging import configure_logging, get_logger
from abx.utils.seeding import set_global_seeds


app = typer.Typer(
    name="abx",
    help="SpaceQA Artemis A/B evaluation and fine-tuning toolkit.",
    no_args_is_help=True,
)
configure_app = typer.Typer(
    name="configure",
    help="Configuration file helpers.",
    invoke_without_command=True,
    no_args_is_help=True,
)
pdf_app = typer.Typer(name="pdf", help="Offline PDF preparation workflow.")
dataset_app = typer.Typer(name="dataset", help="Dataset assembly and auditing CLI.")
train_app = typer.Typer(name="train", help="Training utilities for deterministic sanity runs.")
repo_app = typer.Typer(name="repo", help="Repository documentation helpers.")
teacher_app = typer.Typer(name="teacher", help="Offline teacher diagnostics and dry-runs.")
eval_app = typer.Typer(name="eval", help="Deterministic student evaluation pipeline.")

app.add_typer(pdf_app, name="pdf")
app.add_typer(dataset_app, name="dataset")
app.add_typer(train_app, name="train")
app.add_typer(repo_app, name="repo")
app.add_typer(teacher_app, name="teacher")
app.add_typer(eval_app, name="eval")
app.add_typer(configure_app, name="configure")


_ORIGINAL_TY_OPTION_MAKE_METAVAR = TyperOption.make_metavar
_ORIGINAL_CLICK_MAKE_METAVAR = click.Parameter.make_metavar


def _safe_make_metavar(self: TyperOption, ctx: click.Context | None = None) -> str:  # type: ignore[override]
    if ctx is None:
        if self.metavar is not None:
            return self.metavar
        candidate = getattr(self.type, "name", None)
        if candidate:
            metavar = candidate.upper()
        elif self.name:
            metavar = self.name.upper()
        else:
            metavar = ""
        if self.nargs != 1:
            metavar += "..."
        return metavar
    return _ORIGINAL_TY_OPTION_MAKE_METAVAR(self, ctx)


TyperOption.make_metavar = _safe_make_metavar  # type: ignore[assignment]


def _safe_click_make_metavar(self: click.Parameter, ctx: click.Context | None = None) -> str:  # type: ignore[override]
    if ctx is None:
        if self.metavar is not None:
            return self.metavar
        candidate = getattr(self.type, "name", None)
        if candidate:
            metavar = candidate.upper()
        elif self.name:
            metavar = self.name.upper()
        else:
            metavar = ""
        if self.nargs != 1:
            metavar += "..."
        return metavar
    return _ORIGINAL_CLICK_MAKE_METAVAR(self, ctx)


click.Parameter.make_metavar = _safe_click_make_metavar  # type: ignore[assignment]


LOG = get_logger(__name__)
DEFAULT_CONFIG_PATH = Path("abx.yml")
DEFAULTS_FILE = Path(__file__).resolve().parents[1] / "abx" / "config" / "defaults.yaml"


@app.callback()
def main(
    ctx: typer.Context,
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        help="Path to configuration YAML.",
    ),
    pipeline_config_path: Path = typer.Option(
        None,
        "--pipeline-config",
        help="Path to datasets pipeline YAML (default: datasets.yaml).",
    ),
) -> None:
    """Initialize logging and runtime checks."""
    configure_logging()
    try:
        ensure_mps_available()
    except RuntimeError as err:
        typer.echo(f"[red]MPS check failed:[/red] {err}")
        raise typer.Exit(code=1) from err
    ctx.ensure_object(dict)
    ctx.obj.update(
        {
            "config_path": config_path,
            "pipeline_config_path": pipeline_config_path or Path("datasets.yaml"),
        }
    )


@configure_app.callback()
def configure_command(
    ctx: typer.Context,
    base_model_id: Optional[str] = typer.Option(
        None, help="Base model identifier (e.g. Qwen/Qwen2.5-1.5B-Instruct)."
    ),
    vllm_base_url: Optional[str] = typer.Option(
        None, help="Base URL for the vLLM OpenAI-compatible endpoint."
    ),
    niche_dataset: Optional[Path] = typer.Option(
        None, help="Path to the niche SpaceQA dataset JSONL."
    ),
    niche_task_type: Optional[str] = typer.Option(
        None, help="Task type for the niche dataset (default: qa)."
    ),
) -> None:
    """Write or update abx.yml configuration file."""
    if ctx.invoked_subcommand:
        return
    config_path: Path = ctx.obj["config_path"]
    base_config = load_yaml_config(DEFAULTS_FILE)
    if config_path.exists():
        current = load_yaml_config(config_path)
        base_config = deep_merge_dicts(base_config, current)

    if base_model_id:
        base_config.setdefault("models", {}).setdefault("base", {})["model_id"] = base_model_id
    if vllm_base_url:
        models_cfg = base_config.setdefault("models", {})
        models_cfg.setdefault("base", {})["vllm_base_url"] = vllm_base_url
        models_cfg.setdefault("tuned", {})["vllm_base_url"] = vllm_base_url
    if niche_dataset:
        base_config.setdefault("eval", {}).setdefault("niche", {})["dataset"] = str(niche_dataset)
    if niche_task_type:
        base_config.setdefault("eval", {}).setdefault("niche", {})["task_type"] = niche_task_type

    config = AbxConfig.model_validate(base_config)
    save_yaml_config(config.dump_dict(), config_path)
    typer.echo(f"[green]Configuration written to {config_path}[/green]")


@configure_app.command("set")
def configure_set_command(
    ctx: typer.Context,
    key: str = typer.Option(..., "--key", help="Dotted key to update (e.g. eval.niche.dataset)."),
    value: str = typer.Option(..., "--value", help="YAML-encoded value to assign."),
) -> None:
    """Set a configuration value by dotted path."""
    config_path: Path = ctx.obj["config_path"]
    config_data = load_yaml_file(config_path)
    parsed_value = yaml.safe_load(value)
    set_config_value(config_data, key, parsed_value)
    write_yaml_atomic(config_path, config_data)
    typer.echo(f"[green]Updated[/green] {key} in {config_path}")


@configure_app.command("upgrade")
def configure_upgrade_command(ctx: typer.Context) -> None:
    """Upgrade configuration defaults for new dataset locations."""
    config_path: Path = ctx.obj["config_path"]
    config_data = load_yaml_file(config_path)
    updated = False
    dataset_value = get_config_value(config_data, "eval.niche.dataset")
    if dataset_value and str(dataset_value) == "data/spaceqa_artemis.jsonl":
        set_config_value(config_data, "eval.niche.dataset", "data/train.jsonl")
        updated = True
    val_dataset_value = get_config_value(config_data, "eval.niche.val_dataset")
    if val_dataset_value is not None:
        if str(val_dataset_value) != "data/val.jsonl":
            set_config_value(config_data, "eval.niche.val_dataset", "data/val.jsonl")
            updated = True
    if updated:
        write_yaml_atomic(config_path, config_data)
        typer.echo(f"[green]Configuration upgraded[/green] in {config_path}")
    else:
        typer.echo(f"[yellow]No upgrades applied[/yellow]; configuration already current.")


@pdf_app.command("ocr")
def pdf_ocr_command(
    ctx: typer.Context,
    mode: Optional[str] = typer.Option(
        None,
        "--mode",
        help="OCR mode: auto|all|none (default: config value).",
    ),
    dpi: Optional[int] = typer.Option(None, "--dpi", help="DPI override (300 or 400)."),
    lang: Optional[str] = typer.Option(None, "--lang", help="Tesseract language (e.g. eng)."),
    subset: Optional[int] = typer.Option(
        None,
        "--subset",
        help="Process only the first N PDFs (useful for smoke tests).",
    ),
) -> None:
    """Create OCR sandwich PDFs and stats."""
    allowed_modes = {"auto", "all", "none"}
    if mode and mode not in allowed_modes:
        raise typer.BadParameter(f"Invalid mode '{mode}'. Choose from {sorted(allowed_modes)}.")
    if dpi and dpi not in {300, 400}:
        raise typer.BadParameter("DPI must be 300 or 400.")
    pipeline_config = _load_pipeline_config(ctx)
    try:
        stats = ocr_sandwich_pdfs(pipeline_config, mode=mode, dpi=dpi, lang=lang, subset=subset)
    except PipelineStageError as err:
        typer.echo(f"[red]PDF OCR failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo(
        f"[green]OCR complete[/green]: processed {len(stats)} PDFs → {pipeline_config.resolve_paths().ocr_pdf_dir}"
    )


@pdf_app.command("extract")
def pdf_extract_command(
    ctx: typer.Context,
    subset: Optional[int] = typer.Option(
        None,
        "--subset",
        help="Process only the first N PDFs (matches --subset from OCR).",
    ),
) -> None:
    """Extract native and/or OCR channels into structured JSONL."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        extract_native_channel(pipeline_config, subset=subset)
        extract_ocr_channel(pipeline_config, subset=subset)
    except PipelineStageError as err:
        typer.echo(f"[red]PDF extraction failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo("[green]Extraction complete[/green].")


@pdf_app.command("fuse")
def pdf_fuse_command(
    ctx: typer.Context,
    subset: Optional[int] = typer.Option(
        None,
        "--subset",
        help="Process only the first N PDFs (mirrors earlier stages).",
    ),
) -> None:
    """Fuse native and OCR channels per page."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        fuse_channels(pipeline_config, subset=subset)
    except PipelineStageError as err:
        typer.echo(f"[red]Fusion failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo("[green]Fusion complete[/green].")


@pdf_app.command("chunk")
def pdf_chunk_command(
    ctx: typer.Context,
    subset: Optional[int] = typer.Option(
        None,
        "--subset",
        help="Process only the first N PDFs when generating chunks.",
    ),
) -> None:
    """Chunk fused blocks deterministically."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        rows = chunk_fused_corpus(pipeline_config, subset=subset)
    except PipelineStageError as err:
        typer.echo(f"[red]Chunking failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo(
        f"[green]Chunking complete[/green]: generated {len(rows)} chunks → {pipeline_config.resolve_paths().chunks_dir}"
    )


@dataset_app.command("build")
def dataset_build_command(
    ctx: typer.Context,
    schema: Optional[str] = typer.Option(None, help="Schema override: sft_qa|chat."),
    split: Optional[str] = typer.Option(None, help="Doc-level split ratio (e.g. 90/10)."),
    legacy_answer: bool = typer.Option(
        False,
        "--legacy-answer",
        is_flag=True,
        help="Fill answers by truncating context instead of waiting for teacher distillation.",
    ),
) -> None:
    """Build train/val datasets from chunk metadata."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        splits = pipeline_build_dataset(
            pipeline_config,
            schema_type=schema,
            split_spec=split,
            legacy_answer=legacy_answer,
            cli_argv=sys.argv,
        )
    except PipelineStageError as err:
        typer.echo(f"[red]Dataset build failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo(
        f"[green]Dataset built[/green]: train={len(splits['train'].rows)} "
        f"val={len(splits['val'].rows)} → {pipeline_config.resolve_paths().data_dir}"
    )


@dataset_app.command("audit")
def dataset_audit_command(
    ctx: typer.Context,
    allow_requeue: bool = typer.Option(
        False,
        "--allow-requeue",
        is_flag=True,
        help="Exit success even if requeue items exist.",
    ),
) -> None:
    """Run deterministic dataset gate checks."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        findings = pipeline_audit_dataset(pipeline_config, allow_requeue=allow_requeue)
    except PipelineStageError as err:
        typer.echo(f"[red]Dataset audit failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo("[green]Dataset audit passed[/green].")
    typer.echo(json.dumps(findings, indent=2))


@dataset_app.command(
    "distill",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def dataset_distill_command(
    ctx: typer.Context,
) -> None:
    """Rebuild the dataset and run offline teacher distillation."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        extra_args = list(ctx.args)
        subset = _extract_option(extra_args, ["--subset"], cast=int, default=None, option_name="--subset")
        row_limit = _extract_option(extra_args, ["--num-docs", "--n"], cast=int, default=None, option_name="--num-docs")
        max_per_doc = _extract_option(extra_args, ["--max-per-doc"], cast=int, default=None, option_name="--max-per-doc")
        temperature = _extract_option(extra_args, ["--temperature"], cast=float, default=None, option_name="--temperature")
        ctx_window = _extract_option(extra_args, ["--ctx-window"], cast=int, default=None, option_name="--ctx-window")
        min_answer_chars = _extract_option(
            extra_args,
            ["--min-answer-chars"],
            cast=int,
            default=None,
            option_name="--min-answer-chars",
        )
        max_overlap_ratio = _extract_option(
            extra_args,
            ["--max-overlap-ratio"],
            cast=float,
            default=None,
            option_name="--max-overlap-ratio",
        )
        run_ctx = _create_run_context(pipeline_config.resolve_paths().runs_dir, "distill")
        dataset_stage = run_ctx.root / "dataset"
        stats = pipeline_run_distill(
            pipeline_config,
            subset=subset,
            row_limit=row_limit,
            max_per_doc=max_per_doc,
            temperature=temperature,
            ctx_window=ctx_window,
            min_answer_chars=min_answer_chars,
            max_overlap_ratio=max_overlap_ratio,
            run_dir=run_ctx.stage_dir,
            dataset_snapshot_dir=dataset_stage,
            cli_argv=sys.argv,
        )
    except PipelineStageError as err:
        typer.echo(f"[red]Dataset distillation failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo(
        f"[green]Distillation complete[/green]: accepted={stats.accepted} generated={stats.generated} cache_hits={stats.cache_hits}"
    )
    typer.echo(
        json.dumps(
            {
                "rejected": stats.rejected,
                "split_counts": stats.split_counts,
                "manifest": str((run_ctx.stage_dir / "manifest.json").resolve()),
            },
            indent=2,
        )
    )


@dataset_app.command("migrate-ctx-ids")
def dataset_migrate_context_ids_command(
    ctx: typer.Context,
    file: List[Path] = typer.Option(
        [],
        "--file",
        help="Dataset JSONL file to migrate (repeat flag for multiple files).",
    ),
) -> None:
    """Backfill missing context_ids fields in dataset JSONL files."""
    pipeline_config = _load_pipeline_config(ctx)
    resolved = pipeline_config.resolve_paths()
    default_targets = [
        resolved.data_dir / name
        for name in ("train.jsonl", "val.jsonl")
        if (resolved.data_dir / name).exists()
    ]
    targets = file or default_targets
    if not targets:
        typer.echo("[yellow]No dataset files found to migrate.[/yellow]")
        return
    for target in targets:
        try:
            backfill_context_ids(target)
        except FileNotFoundError as err:
            raise typer.BadParameter(str(err)) from err
        typer.echo(f"[green]Backfilled context_ids[/green] in {target}")


@teacher_app.command("check")
def teacher_check_command(
    ctx: typer.Context,
    temperature: Optional[float] = typer.Option(None, "--temperature", help="Override teacher temperature for the check."),
    ctx_window: Optional[int] = typer.Option(None, "--ctx-window", help="Override context window for the check."),
) -> None:
    """Verify teacher engine configuration and binaries."""
    pipeline_config = _load_pipeline_config(ctx)
    teacher_cfg = pipeline_config.teacher
    updates: Dict[str, object] = {}
    if temperature is not None:
        updates["temperature"] = temperature
    if ctx_window is not None:
        updates["ctx_window"] = ctx_window
    if updates:
        teacher_cfg = teacher_cfg.model_copy(update=updates)
    try:
        engine = build_teacher_engine(teacher_cfg, pipeline_config.resolve_paths().root)
    except PipelineStageError as err:
        typer.echo(f"[red]Teacher check failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo(json.dumps(engine.describe(), indent=2))


@teacher_app.command(
    "dry-run",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def teacher_dry_run_command(
    ctx: typer.Context,
) -> None:
    """Run the teacher on a few docs and display gate decisions."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        extra_args = list(ctx.args)
        num_docs = _extract_option(extra_args, ["--num-docs", "--n"], cast=int, default=5, option_name="--num-docs")
        max_per_doc = _extract_option(extra_args, ["--max-per-doc"], cast=int, default=None, option_name="--max-per-doc")
        temperature = _extract_option(extra_args, ["--temperature"], cast=float, default=None, option_name="--temperature")
        ctx_window = _extract_option(extra_args, ["--ctx-window"], cast=int, default=None, option_name="--ctx-window")
        results = pipeline_teacher_dry_run(
            pipeline_config,
            n_docs=num_docs,
            max_per_doc=max_per_doc,
            temperature=temperature,
            ctx_window=ctx_window,
        )
    except PipelineStageError as err:
        typer.echo(f"[red]Teacher dry-run failed:[/red] {err}")
        raise typer.Exit(code=1)
    if not results:
        typer.echo("[yellow]No chunk metadata available for dry-run.[/yellow]")
        return
    for idx, sample in enumerate(results, start=1):
        status = sample.get("status", "unknown").upper()
        reason = sample.get("reason", status)
        typer.echo(
            f"[{idx}] {sample['doc_id']}/{sample['chunk_id']} cache={sample['cached']} status={status}:{reason} "
            f"overlap={sample.get('overlap', 0.0):.2f}"
        )
        preview = sample["answer"]
        if len(preview) > 160:
            preview = preview[:157].rstrip() + "..."
        typer.echo(f"    {preview}")


@train_app.command(
    "smoke-test",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def train_smoke_test_command(
    ctx: typer.Context,
    resume: bool = typer.Option(False, "--resume", help="Resume from latest checkpoint if available."),
) -> None:
    """Run smoke test with TinyModel (100 steps, for CI/testing only)."""
    typer.echo("⚠️  WARNING: This is a smoke test using TinyModel, not production training!")
    pipeline_config = _load_pipeline_config(ctx)
    try:
        extra_args = list(ctx.args)
        seed = _extract_option(
            extra_args,
            ["--seed", "-s"],
            cast=int,
            default=None,
            option_name="--seed",
        )
        run_ctx = _create_run_context(pipeline_config.resolve_paths().runs_dir, "training")
        summary = run_tiny_training(
            pipeline_config,
            resume=resume,
            run_dir=run_ctx.stage_dir,
            seed_override=seed,
            cli_argv=sys.argv,
        )
    except PipelineStageError as err:
        typer.echo(f"[red]Tiny training failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo(
        f"[green]Tiny training completed[/green]: train_rows={summary['train_rows']} val_rows={summary['val_rows']} "
        f"manifest={summary['manifest']}"
    )


@train_app.command(
    "full",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def train_full_command(
    ctx: typer.Context,
) -> None:
    """DEPRECATED: Use 'abx train lora' instead."""
    typer.echo("❌ DEPRECATED: 'abx train full' uses TinyModel, not a real model.", err=True)
    typer.echo("   Use: abx train lora", err=True)
    typer.echo("\nContinue anyway? (for debugging only)", err=True)
    if not typer.confirm(""):
        raise typer.Exit(1)

    pipeline_config = _load_pipeline_config(ctx)
    try:
        extra_args = list(ctx.args)
        seed = _extract_option(
            extra_args,
            ["--seed", "-s"],
            cast=int,
            default=None,
            option_name="--seed",
        )
        run_ctx = _create_run_context(pipeline_config.resolve_paths().runs_dir, "training")
        summary = run_training(
            pipeline_config,
            seed,
            "full",
            run_dir=run_ctx.stage_dir,
            cli_argv=sys.argv,
        )
    except PipelineStageError as err:
        typer.echo(f"[red]Full training failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo(
        f"[green]Full training completed[/green]: train_rows={summary['train_rows']} val_rows={summary['val_rows']} "
        f"manifest={summary['manifest']}"
    )


@train_app.command(
    "lora",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def train_lora_command(
    ctx: typer.Context,
) -> None:
    """Fine-tune student model with LoRA on distilled dataset."""
    pipeline_config = _load_pipeline_config(ctx)
    resolved = pipeline_config.resolve_paths()

    # Parse CLI arguments
    extra_args = list(ctx.args)
    seed = _extract_option(extra_args, ["--seed", "-s"], cast=int, default=None, option_name="--seed")
    base_model = _extract_option(extra_args, ["--base-model"], cast=str, default=None, option_name="--base-model")
    checkpoint = _extract_option(extra_args, ["--checkpoint"], cast=str, default=None, option_name="--checkpoint")

    # Validate distilled dataset exists
    train_path = resolved.data_dir / "train.jsonl"
    val_path = resolved.data_dir / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        typer.echo("❌ Distilled dataset not found. Run 'abx dataset distill' first.", err=True)
        raise typer.Exit(1)

    # Load and validate samples from both splits
    from abx.io.datasets import load_niche_dataset

    train_samples = load_niche_dataset(train_path)
    val_samples = load_niche_dataset(val_path)
    all_samples = train_samples + val_samples

    # Check all rows have distill_status="ok"
    # Note: NicheSample objects don't have distill_status; we check the raw JSONL
    def _count_pending(path: Path) -> int:
        pending = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    if row.get("distill_status") != "ok":
                        pending += 1
        return pending

    pending_train = _count_pending(train_path)
    pending_val = _count_pending(val_path)
    total_pending = pending_train + pending_val
    if total_pending > 0:
        typer.echo(f"❌ {total_pending} rows not distilled. Run 'abx dataset distill' to complete.", err=True)
        raise typer.Exit(1)

    # Resolve base model
    base_model_id = base_model or pipeline_config.tuning.base_model
    if not base_model_id:
        typer.echo("❌ No base model specified. Add tuning.base_model to datasets.yaml or use --base-model", err=True)
        raise typer.Exit(1)

    typer.echo(f"🚀 Starting LoRA training: {base_model_id}")
    typer.echo(f"   Train: {len(train_samples)} samples")
    typer.echo(f"   Val:   {len(val_samples)} samples")

    # Prepare tokenizer and chunk lookup
    chunk_meta = load_chunk_metadata(resolved.chunks_dir)
    chunk_lookup = {chunk.chunk_id: chunk.text for chunk in chunk_meta}
    tokenizer = _prepare_tokenizer(base_model_id)

    # Prepare datasets
    train_dataset, eval_dataset = prepare_lora_datasets(
        samples=all_samples,
        tokenizer=tokenizer,
        max_length=pipeline_config.schema_cfg.max_seq_len,
        val_split=pipeline_config.tuning.val_split,
        seed=seed or pipeline_config.project.seed,
        context_lookup=chunk_lookup,
    )

    # Setup output directory
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_dir = Path(checkpoint) if checkpoint else (resolved.runs_dir / timestamp / "lora_training")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run LoRA training
    try:
        result, tokenizer = train_lora(
            base_model_id=base_model_id,
            output_dir=output_dir,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            config=pipeline_config.tuning,
        )
    except Exception as err:
        typer.echo(f"[red]LoRA training failed:[/red] {err}")
        raise typer.Exit(code=1)

    # Save tokenizer
    checkpoint_dir = output_dir / "checkpoints"
    tokenizer.save_pretrained(checkpoint_dir)

    # Write manifest
    manifest = {
        "stage": "lora_training",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "base_model": base_model_id,
        "checkpoint_dir": str(checkpoint_dir),
        "best_val_loss": result.best_val_loss,
        "final_train_loss": result.final_train_loss,
        "tuning_config": {
            "rank": pipeline_config.tuning.rank,
            "alpha": pipeline_config.tuning.alpha,
            "dropout": pipeline_config.tuning.dropout,
            "target_modules": pipeline_config.tuning.target_modules,
            "lr": pipeline_config.tuning.lr,
        },
        "dataset": {
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
        },
    }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    typer.echo(f"✅ Training complete!")
    typer.echo(f"   Checkpoint: {checkpoint_dir}")
    typer.echo(f"   Best val loss: {result.best_val_loss:.4f}")

    # Auto-export to GGUF
    if typer.confirm("\n📦 Export to GGUF?", default=True):
        export_gguf_after_training(checkpoint_dir, base_model_id, output_dir, pipeline_config)


@repo_app.command("docs")
def repo_docs_command(ctx: typer.Context) -> None:
    """Regenerate README.md and DATASETS.md."""
    pipeline_config = _load_pipeline_config(ctx)
    update_repo_docs(pipeline_config)
    typer.echo("[green]Repository docs refreshed[/green].")


@eval_app.command(
    "run",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def eval_run_command(
    ctx: typer.Context,
) -> None:
    """Evaluate the student model on a JSONL set.

    Options: --eval-file PATH, --n INT, --examples INT, --engine {llama.cpp,torch}, --pdf/--pdf=false.
    """
    parsed_args = _parse_eval_run_cli(list(ctx.args))
    eval_file = Path(parsed_args.get("eval_file") or "data/eval.jsonl")
    limit = parsed_args.get("n")
    examples = parsed_args.get("examples")
    pdf = parsed_args.get("pdf")
    engine_name = parsed_args.get("engine")
    if engine_name is not None:
        engine_name = str(engine_name).strip().lower()
        if engine_name not in {"llama.cpp", "torch"}:
            raise typer.BadParameter("--engine must be either 'llama.cpp' or 'torch'.")
    pipeline_config = _load_pipeline_config(ctx)
    resolved = pipeline_config.resolve_paths()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = resolved.reports_dir / "eval" / timestamp
    summary = pipeline_run_eval(
        pipeline_config.student,
        eval_file,
        out_dir,
        project_cfg=pipeline_config,
        limit=limit if limit and limit > 0 else None,
        example_count=max(0, examples if examples is not None else 20),
        overlap_threshold=pipeline_config.distill.overlap_lcs_max,
        make_pdf=bool(pdf),
        cli_argv=sys.argv,
        student_engine=engine_name,  # type: ignore[arg-type]
        timeout_seconds=parsed_args.get("timeout_seconds"),
    )
    for warning in summary.get("warnings", []):
        typer.echo(f"[yellow]Warning[/yellow]: {warning}")
    typer.echo(
        f"[green]Evaluation complete[/green]: dir={out_dir} "
        f"EM={summary['summary']['exact_match']:.3f} "
        f"F1={summary['summary']['token_f1']:.3f} "
        f"ROUGE-L={summary['summary']['rouge_l']:.3f}"
    )


@eval_app.command(
    "compare",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def eval_compare_command(
    ctx: typer.Context,
) -> None:
    """Compare two eval runs and emit diff artifacts.

    Options: --a PATH, --b PATH, --out-dir PATH, --pdf/--pdf=false.
    """
    parsed_args = _parse_eval_compare_cli(list(ctx.args))
    dir_a = parsed_args.get("dir_a") or os.environ.get("ABX_EVAL_COMPARE_A")
    dir_b = parsed_args.get("dir_b") or os.environ.get("ABX_EVAL_COMPARE_B")
    pdf = bool(parsed_args.get("pdf"))
    out_dir_override = parsed_args.get("out_dir")
    if not dir_a:
        raise typer.BadParameter("Missing --a or ABX_EVAL_COMPARE_A for baseline eval directory.")
    if not dir_b:
        raise typer.BadParameter("Missing --b or ABX_EVAL_COMPARE_B for trained eval directory.")
    pipeline_config = _load_pipeline_config(ctx)
    resolved = pipeline_config.resolve_paths()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    compare_dir = (Path(out_dir_override) if out_dir_override else (resolved.reports_dir / "eval_compare" / timestamp)).resolve()
    summary = pipeline_compare_evals(
        Path(dir_a),
        Path(dir_b),
        compare_dir,
        make_pdf=pdf,
        cli_argv=sys.argv,
    )
    for warning in summary.get("warnings", []):
        typer.echo(f"[yellow]Warning[/yellow]: {warning}")
    delta_f1 = summary["delta"]["token_f1"]["absolute"]
    delta_em = summary["delta"]["exact_match"]["absolute"]
    typer.echo(
        f"[green]Comparison complete[/green]: dir={compare_dir} "
        f"ΔEM={delta_em:+.3f} ΔF1={delta_f1:+.3f}"
    )


@app.command("eval-base")
def eval_base(
    ctx: typer.Context,
    run_root: Optional[Path] = typer.Option(
        None,
        help="Existing run directory to reuse. Defaults to creating a new timestamped run.",
    ),
    mmlu_subjects: Optional[List[str]] = typer.Option(
        None,
        "--mmlu-subjects",
        help="Comma-separated MMLU subjects; if omitted, load all subjects.",
    ),
    mmlu_subjects_extra: List[str] = typer.Argument([], hidden=True, metavar=""),
) -> None:
    """DEPRECATED: Use 'abx eval run' with datasets.yaml."""
    typer.echo("⚠️  DEPRECATED: Use 'abx eval run' for new workflows", err=True)
    config, paths = _load_config(ctx)

    def _parse_subjects(values: List[str]) -> List[str]:
        parsed: List[str] = []
        for value in values:
            if not value:
                continue
            chunks = [chunk.strip() for chunk in value.split(",")]
            parsed.extend(chunk for chunk in chunks if chunk)
        return parsed

    raw_subjects: List[str] = []
    if mmlu_subjects:
        raw_subjects.extend(mmlu_subjects)
    if mmlu_subjects_extra:
        raw_subjects.extend(mmlu_subjects_extra)

    parsed_subjects = _parse_subjects(raw_subjects)
    if parsed_subjects:
        config.datasets.setdefault("mmlu", {})["subjects"] = parsed_subjects
    seed_info = set_global_seeds(config.project.seed)
    LOG.info("Global seeds set to %s", seed_info.project_seed)
    run_ctx = _create_run_context(paths.runs, "base", run_root)
    model = _build_model(config.models.base)
    retrieval_index, chunk_lookup = _prepare_retrieval(config)
    try:
        artifacts = run_evaluations(
            config=config,
            model=model,
            seed=seed_info.project_seed,
            retrieval_index=retrieval_index,
            chunk_lookup=chunk_lookup,
        )
        figures = _persist_eval_outputs(
            stage_dir=run_ctx.stage_dir,
            artifacts=artifacts,
            stage="base",
        )
        manifest = _build_manifest(
            config=config,
            stage="eval-base",
            run_ctx=run_ctx,
            model_config=config.models.base,
            extra={
                "artifacts_file": str((run_ctx.stage_dir / "artifacts.json").resolve()),
                "figures": {k: str(v.resolve()) for k, v in figures.items()},
            },
        )
        save_manifest(run_ctx.stage_dir / "run.json", manifest)
        write_json(run_ctx.stage_dir / "artifacts.json", serialize_payload(artifacts))
        typer.echo(f"[green]Base evaluation complete under {run_ctx.stage_dir}[/green]")
    finally:
        _close_model(model)


@app.command("finetune")
def finetune_command(
    ctx: typer.Context,
    output_subdir: str = typer.Option(
        "tuned-checkpoint",
        help="Sub-directory name under the run directory to store LoRA weights.",
    ),
    run_root: Optional[Path] = typer.Option(
        None,
        help="Existing run directory to reuse; defaults to a new timestamped run.",
    ),
) -> None:
    """DEPRECATED: Use 'abx train lora' instead."""
    typer.echo("⚠️  DEPRECATED: Use 'abx train lora' for new workflows", err=True)
    config, paths = _load_config(ctx)
    seed_info = set_global_seeds(config.project.seed)
    run_ctx = _create_run_context(paths.runs, "finetune", run_root)

    niche_samples = load_niche_dataset(config.eval.niche.dataset)
    validate_niche_samples(niche_samples)
    chunk_lookup = _chunk_lookup(config)

    tokenizer = _prepare_tokenizer(config.models.base.model_id)
    train_dataset, eval_dataset = prepare_lora_datasets(
        samples=niche_samples,
        tokenizer=tokenizer,
        max_length=config.eval.decode_params.max_new_tokens * 2 + 256,
        val_split=config.tuning.val_split,
        seed=seed_info.project_seed,
        context_lookup=chunk_lookup,
    )
    output_dir = run_ctx.stage_dir / output_subdir
    result, tokenizer = train_lora(
        base_model_id=config.models.base.model_id,
        output_dir=output_dir,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=config.tuning,
    )
    manifest = _build_manifest(
        config=config,
        stage="finetune",
        run_ctx=run_ctx,
        model_config=config.models.base,
        extra={
            "checkpoint_dir": str(result.checkpoint_dir.resolve()),
            "best_val_loss": result.best_val_loss,
            "final_train_loss": result.final_train_loss,
        },
    )
    save_manifest(run_ctx.stage_dir / "run.json", manifest)
    typer.echo(f"[green]LoRA checkpoint saved to {output_dir}[/green]")


@app.command("eval-tuned")
def eval_tuned(
    ctx: typer.Context,
    run_root: Optional[Path] = typer.Option(
        None,
        help="Existing run directory to reuse; defaults to a new timestamped run.",
    ),
) -> None:
    """DEPRECATED: Use 'abx eval run' with datasets.yaml."""
    typer.echo("⚠️  DEPRECATED: Use 'abx eval run' for new workflows", err=True)
    config, paths = _load_config(ctx)
    seed_info = set_global_seeds(config.project.seed)
    run_ctx = _create_run_context(paths.runs, "tuned", run_root)
    model = _build_model(config.models.tuned)
    retrieval_index, chunk_lookup = _prepare_retrieval(config)
    try:
        artifacts = run_evaluations(
            config=config,
            model=model,
            seed=seed_info.project_seed,
            retrieval_index=retrieval_index,
            chunk_lookup=chunk_lookup,
        )
        figures = _persist_eval_outputs(
            stage_dir=run_ctx.stage_dir,
            artifacts=artifacts,
            stage="tuned",
        )
        manifest = _build_manifest(
            config=config,
            stage="eval-tuned",
            run_ctx=run_ctx,
            model_config=config.models.tuned,
            extra={
                "artifacts_file": str((run_ctx.stage_dir / "artifacts.json").resolve()),
                "figures": {k: str(v.resolve()) for k, v in figures.items()},
            },
        )
        save_manifest(run_ctx.stage_dir / "run.json", manifest)
        write_json(run_ctx.stage_dir / "artifacts.json", serialize_payload(artifacts))
        typer.echo(f"[green]Tuned evaluation complete under {run_ctx.stage_dir}[/green]")
    finally:
        _close_model(model)


@app.command("report")
def report_command(
    ctx: typer.Context,
    outputs: list[str] = typer.Option(
        ["Base.pdf", "Finetuned.pdf"],
        "--outputs",
        help="Report outputs to generate.",
    ),
    compare_output: Optional[str] = typer.Option(
        "Compare.pdf",
        "--compare",
        help="Optional comparison PDF filename.",
    ),
    run_dir: Optional[Path] = typer.Option(
        None,
        help="Run directory containing base and tuned subfolders.",
    ),
) -> None:
    """DEPRECATED: Use 'abx eval compare'."""
    typer.echo("⚠️  DEPRECATED: Use 'abx eval compare' for new workflows", err=True)
    config, paths = _load_config(ctx)
    run_root = run_dir or _latest_run_dir(paths.runs)
    if run_root is None:
        typer.echo("[red]No run directories found. Run evaluations first.[/red]")
        raise typer.Exit(1)

    base_artifacts = _load_stage_artifacts(run_root / "base")
    tuned_artifacts = _load_stage_artifacts(run_root / "tuned")

    base_figures = {
        "general": run_root / "base" / "plots" / "general_accuracy.png",
        "spaceqa": run_root / "base" / "plots" / "spaceqa_metrics.png",
    }
    tuned_figures = {
        "general": run_root / "tuned" / "plots" / "general_accuracy.png",
        "spaceqa": run_root / "tuned" / "plots" / "spaceqa_metrics.png",
    }

    system_info = _system_info()

    for output in outputs:
        target = run_root / output
        stage = "Base" if "base" in output.lower() else "Finetuned"
        artifacts = base_artifacts if stage == "Base" else tuned_artifacts
        figure_paths = base_figures if stage == "Base" else tuned_figures
        build_eval_report(
            output_path=target,
            title=f"{stage} Evaluation Report",
            run_info=system_info,
            artifacts=artifacts,
            figure_paths=figure_paths,
            example_count=config.report.include_examples,
        )
        typer.echo(f"[green]Report written to {target}[/green]")

    if compare_output:
        comparison = compare_runs(base_artifacts, tuned_artifacts, seed=config.project.seed)
        comparison_plot = run_root / "compare_deltas.png"
        plot_comparison_deltas(
            list(comparison.general.values()) + list(comparison.niche.values()),
            comparison_plot,
        )
        build_comparison_report(
            output_path=run_root / compare_output,
            title="Base vs Tuned Comparison",
            run_info=system_info,
            comparison=comparison,
            figure_path=comparison_plot,
        )
        typer.echo(f"[green]Comparison report written to {run_root / compare_output}[/green]")


@app.command("all")
def run_all(ctx: typer.Context) -> None:
    """Run the full pipeline: configure -> eval-base -> finetune -> eval-tuned -> report."""
    config, paths = _load_config(ctx)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_root = paths.runs / timestamp
    run_root.mkdir(parents=True, exist_ok=True)

    eval_base(ctx, run_root=run_root)
    finetune_command(ctx, run_root=run_root)
    eval_tuned(ctx, run_root=run_root)
    report_command(ctx, run_dir=run_root)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


class RunContext:
    """Context for a stage run."""

    def __init__(self, root: Path, stage_dir: Path, timestamp: str) -> None:
        self.root = root
        self.stage_dir = stage_dir
        self.timestamp = timestamp


def _load_config(ctx: typer.Context) -> tuple[AbxConfig, Paths]:
    config_path: Path = ctx.obj["config_path"]
    config = load_config(config_path, DEFAULTS_FILE)
    paths = config.resolved_paths(Path.cwd())
    paths.runs.mkdir(parents=True, exist_ok=True)
    return config, paths


def _load_pipeline_config(ctx: typer.Context):
    cfg_path: Path = ctx.obj["pipeline_config_path"]
    return load_dataset_pipeline_config(cfg_path)


def _build_model(config: BaseModelConfig) -> ModelInterface:
    if config.kind == "vllm":
        return VLLMAdapter(
            base_url=str(config.vllm_base_url),
            model_id=config.model_id or "",
            timeout=config.request_timeout,
            max_batch_size=config.max_batch_size,
        )
    if config.kind == "hf_local":
        return HFLocalAdapter(
            checkpoint_path=str(config.checkpoint_path),
            tokenizer_id=config.tokenizer_id or config.model_id,
        )
    raise typer.BadParameter(f"Unsupported model backend: {config.kind}")


def _close_model(model: ModelInterface) -> None:
    close = getattr(model, "close", None)
    if callable(close):
        close()


def _prepare_retrieval(config: AbxConfig):
    chunk_meta = load_chunk_metadata(config.corpus.chunks_dir)
    chunk_lookup = {chunk.chunk_id: chunk.text for chunk in chunk_meta}
    if config.retrieval.enabled and chunk_meta:
        from abx.retrieval.embed import build_index

        index = build_index(chunk_meta)
    else:
        index = None
    return index, chunk_lookup


def _chunk_lookup(config: AbxConfig) -> Dict[str, str]:
    chunk_meta = load_chunk_metadata(config.corpus.chunks_dir)
    return {chunk.chunk_id: chunk.text for chunk in chunk_meta}


def _persist_eval_outputs(stage_dir: Path, artifacts: EvalRunArtifacts, stage: str):
    metrics_dir = stage_dir / "metrics"
    samples_dir = stage_dir / "samples"
    plots_dir = stage_dir / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    write_json(
        metrics_dir / "general.json",
        [asdict(metric) for metric in artifacts.general.task_metrics],
    )
    write_csv(
        samples_dir / "general_samples.csv",
        [
            {
                "id": sample.id,
                "task": sample.task,
                "correct": sample.correct,
                "gold_index": sample.gold_index,
                "predicted_index": sample.predicted_index,
                "latency": sample.latency,
                "prompt_tokens": sample.usage.prompt_tokens,
                "completion_tokens": sample.usage.completion_tokens,
                "prediction_text": sample.prediction_text,
            }
            for sample in artifacts.general.samples
        ],
    )
    write_json(metrics_dir / "spaceqa.json", asdict(artifacts.niche.metrics))
    write_jsonl(
        samples_dir / "spaceqa_samples.jsonl",
        [
            {
                "id": sample.id,
                "question": sample.question,
                "reference": sample.reference,
                "prediction": sample.prediction,
                "em": sample.em,
                "f1": sample.f1,
                "latency": sample.latency,
                "usage": asdict(sample.usage),
                "retrieval_chunks": sample.retrieval_chunks,
            }
            for sample in artifacts.niche.samples
        ],
    )

    general_plot = plots_dir / "general_accuracy.png"
    spaceqa_plot = plots_dir / "spaceqa_metrics.png"
    plot_general_accuracy(artifacts.general.task_metrics, general_plot)
    plot_spaceqa_metrics(artifacts.niche.metrics, spaceqa_plot)
    return {"general": general_plot, "spaceqa": spaceqa_plot}


def _build_manifest(
    config: AbxConfig,
    stage: str,
    run_ctx: RunContext,
    model_config: BaseModelConfig,
    extra: Dict[str, object] | None = None,
) -> Dict[str, object]:
    manifest = {
        "project": config.project.model_dump(mode="json"),
        "stage": stage,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_ctx.root.resolve()),
        "stage_dir": str(run_ctx.stage_dir.resolve()),
        "model": model_config.model_dump(mode="json"),
        "system": _system_info(),
    }
    if extra:
        manifest.update(extra)
    return manifest


def _create_run_context(
    runs_dir: Path,
    stage: str,
    run_root: Optional[Path] = None,
) -> RunContext:
    if run_root is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        root = runs_dir / timestamp
    else:
        root = run_root
        timestamp = root.name
    stage_dir = root / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    return RunContext(root=root, stage_dir=stage_dir, timestamp=timestamp)


def _load_stage_artifacts(stage_dir: Path) -> EvalRunArtifacts:
    artifacts_path = stage_dir / "artifacts.json"
    if not artifacts_path.exists():
        raise FileNotFoundError(f"Missing artifacts file at {artifacts_path}")
    with artifacts_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return EvalRunArtifacts.from_dict(payload)


def _latest_run_dir(runs_dir: Path) -> Optional[Path]:
    if not runs_dir.exists():
        return None
    candidates = sorted(
        [p for p in runs_dir.iterdir() if p.is_dir()],
        key=lambda p: p.name,
    )
    return candidates[-1] if candidates else None


def _system_info() -> Dict[str, str]:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["mps_available"] = str(torch.backends.mps.is_available())
    except Exception:
        info["torch"] = "unknown"
    return info


def _prepare_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": tok.eos_token})
    tok.padding_side = "left"
    return tok


def export_gguf_after_training(
    checkpoint_dir: Path,
    base_model_id: str,
    run_dir: Path,
    config,
):
    """Auto-export LoRA checkpoint to GGUF."""
    import subprocess

    resolved = config.resolve_paths()
    output_gguf = resolved.runs_dir / run_dir.name / "student_finetuned.gguf"

    export_cmd = [
        sys.executable,
        "tools/export_to_gguf.py",
        "--checkpoint",
        str(checkpoint_dir),
        "--base-hf",
        base_model_id,
        "--out",
        str(output_gguf),
        "--quant",
        "Q4_K_M",
        "--force",
    ]

    typer.echo(f"🔧 Exporting to {output_gguf}...")
    result = subprocess.run(export_cmd, capture_output=True, text=True)

    if result.returncode == 0:
        typer.echo(f"✅ Export successful: {output_gguf}")
        typer.echo("\nNext steps:")
        typer.echo(f"  1. Update datasets.yaml → student.model_path: {output_gguf}")
        typer.echo(f"  2. Run: abx eval run --eval-file data/val.jsonl --pdf")
    else:
        typer.echo("❌ Export failed:", err=True)
        typer.echo(result.stderr, err=True)


if __name__ == "__main__":
    app()
_OPTION_ALIASES = {"--n": "--num-docs"}
_T = TypeVar("_T")


def _extract_bool_flag(args: List[str], option: str) -> Optional[bool]:
    value: Optional[bool] = None
    remaining: List[str] = []
    idx = 0
    truthy = {"1", "true", "yes", "on"}
    falsy = {"0", "false", "no", "off"}
    while idx < len(args):
        token = args[idx]
        if token == option:
            value = True
            idx += 1
            continue
        if token.startswith(f"{option}="):
            candidate = token.split("=", 1)[1].lower()
            if candidate in truthy:
                value = True
            elif candidate in falsy:
                value = False
            else:  # pragma: no cover - defensive input guard
                raise typer.BadParameter(f"{option} expects a boolean value.")
            idx += 1
            continue
        remaining.append(token)
        idx += 1
    args[:] = remaining
    return value


def _extract_option(
    args: List[str],
    aliases: List[str],
    *,
    cast: Callable[[str], _T],
    default: _T,
    option_name: str,
) -> _T:
    value = default
    idx = 0
    remaining: List[str] = []
    while idx < len(args):
        token = args[idx]
        match = next((alias for alias in aliases if token == alias or token.startswith(f"{alias}=")), None)
        if match is None:
            remaining.append(token)
            idx += 1
            continue
        if token.startswith(f"{match}="):
            candidate = token.split("=", 1)[1]
        else:
            idx += 1
            if idx >= len(args):
                raise typer.BadParameter(f"Missing value for {option_name}")
            candidate = args[idx]
        try:
            value = cast(candidate)
        except ValueError as err:  # pragma: no cover - argument validation
            raise typer.BadParameter(f"{option_name} expects a value of type {cast.__name__}") from err
        idx += 1
    args[:] = remaining
    return value


def _parse_eval_run_cli(extra_args: List[str]) -> Dict[str, Optional[object]]:
    args = list(extra_args)
    eval_file = _extract_option(args, ["--eval-file"], cast=str, default=None, option_name="--eval-file")
    limit = _extract_option(args, ["--n"], cast=int, default=None, option_name="--n")
    examples = _extract_option(args, ["--examples"], cast=int, default=None, option_name="--examples")
    engine = _extract_option(args, ["--engine"], cast=str, default=None, option_name="--engine")
    timeout_seconds = _extract_option(
        args,
        ["--timeout-seconds"],
        cast=int,
        default=None,
        option_name="--timeout-seconds",
    )
    pdf = _extract_bool_flag(args, "--pdf")
    if args:
        raise typer.BadParameter(f"Unknown eval run arguments: {' '.join(args)}")
    return {
        "eval_file": eval_file,
        "n": limit,
        "examples": examples,
        "engine": engine,
        "pdf": pdf,
        "timeout_seconds": timeout_seconds,
    }


def _parse_eval_compare_cli(extra_args: List[str]) -> Dict[str, Optional[str]]:
    args = list(extra_args)
    dir_a = _extract_option(args, ["--a"], cast=str, default=None, option_name="--a")
    dir_b = _extract_option(args, ["--b"], cast=str, default=None, option_name="--b")
    out_dir = _extract_option(args, ["--out-dir"], cast=str, default=None, option_name="--out-dir")
    pdf = _extract_bool_flag(args, "--pdf")
    if args:
        raise typer.BadParameter(f"Unknown eval compare arguments: {' '.join(args)}")
    return {
        "dir_a": dir_a,
        "dir_b": dir_b,
        "out_dir": out_dir,
        "pdf": pdf,
    }


def _apply_option_aliases(argv: list[str]) -> None:
    for alias, target in _OPTION_ALIASES.items():
        for idx in range(1, len(argv)):
            arg = argv[idx]
            if arg == alias:
                argv[idx] = target
            elif arg.startswith(f"{alias}="):
                argv[idx] = f"{target}{arg[len(alias):]}"


_apply_option_aliases(sys.argv)
