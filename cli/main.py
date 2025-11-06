"""Typer CLI for the SpaceQA Artemis ABX suite."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import click
import typer
from rich import print as rprint
from typer.core import TyperOption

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
    extract_native_channel,
    extract_ocr_channel,
    fuse_channels,
    load_pipeline_config as load_dataset_pipeline_config,
    ocr_sandwich_pdfs,
    run_tiny_training,
)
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
from abx.utils.env import ensure_mps_available
from abx.utils.logging import configure_logging, get_logger
from abx.utils.seeding import set_global_seeds


app = typer.Typer(
    name="abx",
    help="SpaceQA Artemis A/B evaluation and fine-tuning toolkit.",
    no_args_is_help=True,
)

pdf_app = typer.Typer(name="pdf", help="Offline PDF preparation workflow.")
dataset_app = typer.Typer(name="dataset", help="Dataset assembly and auditing CLI.")
train_app = typer.Typer(name="train", help="Training utilities for deterministic sanity runs.")
repo_app = typer.Typer(name="repo", help="Repository documentation helpers.")

app.add_typer(pdf_app, name="pdf")
app.add_typer(dataset_app, name="dataset")
app.add_typer(train_app, name="train")
app.add_typer(repo_app, name="repo")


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


@app.command("configure")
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
    native: bool = typer.Option(True, "--native", "--skip-native", help="Extract native channel."),
    ocr: bool = typer.Option(True, "--ocr", "--skip-ocr", help="Extract OCR channel."),
    subset: Optional[int] = typer.Option(
        None,
        "--subset",
        help="Process only the first N PDFs (matches --subset from OCR).",
    ),
) -> None:
    """Extract native and/or OCR channels into structured JSONL."""
    if not native and not ocr:
        typer.echo("[yellow]Nothing to do; specify at least one channel.[/yellow]")
        raise typer.Exit()
    pipeline_config = _load_pipeline_config(ctx)
    try:
        if native:
            extract_native_channel(pipeline_config, subset=subset)
        if ocr:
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
    schema: Optional[str] = typer.Option(None, "--schema", help="Schema override: sft_qa|chat."),
    split: Optional[str] = typer.Option(None, "--split", help="Doc-level split ratio (e.g. 90/10)."),
) -> None:
    """Build train/val datasets from chunk metadata."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        splits = pipeline_build_dataset(pipeline_config, schema_type=schema, split_spec=split)
    except PipelineStageError as err:
        typer.echo(f"[red]Dataset build failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo(
        f"[green]Dataset built[/green]: train={len(splits['train'].rows)} "
        f"val={len(splits['val'].rows)} → {pipeline_config.resolve_paths().data_dir}"
    )


@dataset_app.command("audit")
def dataset_audit_command(ctx: typer.Context) -> None:
    """Run deterministic dataset gate checks."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        findings = pipeline_audit_dataset(pipeline_config)
    except PipelineStageError as err:
        typer.echo(f"[red]Dataset audit failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo("[green]Dataset audit passed[/green].")
    typer.echo(json.dumps(findings, indent=2))


@train_app.command("tiny")
def train_tiny_command(
    ctx: typer.Context,
    resume: bool = typer.Option(False, "--resume", help="Resume from latest checkpoint if available."),
) -> None:
    """Run the deterministic tiny training loop."""
    pipeline_config = _load_pipeline_config(ctx)
    try:
        run_tiny_training(pipeline_config, resume=resume)
    except PipelineStageError as err:
        typer.echo(f"[red]Tiny training failed:[/red] {err}")
        raise typer.Exit(code=1)
    typer.echo("[green]Tiny training completed[/green].")


@repo_app.command("docs")
def repo_docs_command(ctx: typer.Context) -> None:
    """Regenerate README.md and DATASETS.md."""
    pipeline_config = _load_pipeline_config(ctx)
    update_repo_docs(pipeline_config)
    typer.echo("[green]Repository docs refreshed[/green].")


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
    """Run base model evaluations."""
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
    """Fine-tune the base model with LoRA on the niche dataset."""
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
    """Evaluate the tuned model."""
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
    """Generate PDF reports."""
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
        "timestamp": datetime.now().isoformat(),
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


if __name__ == "__main__":
    app()
