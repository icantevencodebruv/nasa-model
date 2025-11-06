"""Pydantic-based configuration schema and helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, HttpUrl, ValidationError, model_validator


class ProjectSettings(BaseModel):
    """Global project settings."""

    name: str = "spaceqa_artemis_ab"
    seed: int = 42
    runs_dir: Path = Field(default=Path("runs"))


class BaseModelConfig(BaseModel):
    """Shared configuration for any model backend."""

    kind: Literal["vllm", "hf_local"] = "vllm"
    model_id: Optional[str] = None
    vllm_base_url: Optional[HttpUrl] = None
    checkpoint_path: Optional[Path] = None
    tokenizer_id: Optional[str] = None
    max_batch_size: int = 1
    request_timeout: float = 120.0

    @model_validator(mode="after")
    def _validate_backend(self) -> "BaseModelConfig":
        if self.kind == "vllm":
            if not self.vllm_base_url:
                raise ValueError("vLLM model requires `vllm_base_url` to be set.")
            if not self.model_id:
                raise ValueError("vLLM model requires `model_id` for logging.")
        if self.kind == "hf_local":
            if not self.checkpoint_path:
                raise ValueError(
                    "hf_local model requires `checkpoint_path` pointing to saved weights."
                )
        return self


class ModelsConfig(BaseModel):
    """Configuration for base and tuned models."""

    base: BaseModelConfig
    tuned: BaseModelConfig


class CorpusConfig(BaseModel):
    """Paths and chunking options for the NASA corpus."""

    pdf_dir: Path = Path("./corpus/pdf")
    chunks_dir: Path = Path("./corpus/chunks")
    chunk_size: int = 1200
    chunk_overlap: int = 200


class RetrievalConfig(BaseModel):
    """Retrieval toggle and FAISS configuration."""

    enabled: bool = True
    index_dir: Path = Path("./corpus/index")
    top_k: int = 3
    batch_size: int = 32


class EvalDecodeParams(BaseModel):
    """Shared decoding parameters for evaluations."""

    temperature: float = 0.1
    top_p: float = 0.9
    max_new_tokens: int = 64


class NicheEvalConfig(BaseModel):
    """Configuration for the niche SpaceQA evaluation."""

    name: str = "spaceqa-artemis"
    dataset: Path = Path("./data/spaceqa_artemis.jsonl")
    task_type: Literal["qa"] = "qa"
    max_samples: int = 250


class EvalConfig(BaseModel):
    """Evaluation settings for general benchmarks and the niche dataset."""

    general_tasks: List[str] = Field(
        default_factory=lambda: [
            "arc_easy_100",
            "hellaswag_100",
            "mmlu_100",
            "truthfulqa_mc_100",
        ]
    )
    niche: NicheEvalConfig = Field(default_factory=NicheEvalConfig)
    decode_params: EvalDecodeParams = Field(default_factory=EvalDecodeParams)


class TuningConfig(BaseModel):
    """LoRA tuning hyperparameters."""

    method: Literal["lora"] = "lora"
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    lr: float = 2.0e-4
    epochs: int = 2
    microbatch_size: int = 1
    grad_accum_steps: int = 16
    val_split: float = 0.05
    early_stop_patience: int = 2
    target_modules: Optional[List[str]] = None


class ReportConfig(BaseModel):
    """Report generation options."""

    outputs: List[str] = Field(default_factory=lambda: ["Base.pdf", "Finetuned.pdf"])
    compare_output: Optional[str] = "Compare.pdf"
    include_examples: int = 5


class Paths(BaseModel):
    """Resolved filesystem paths derived from configuration."""

    root: Path
    runs: Path
    corpus_pdf: Path
    corpus_chunks: Path
    retrieval_index: Path


class AbxConfig(BaseModel):
    """Top-level configuration object."""

    project: ProjectSettings = Field(default_factory=ProjectSettings)
    models: ModelsConfig
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    datasets: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    def resolved_paths(self, root: Path | None = None) -> Paths:
        base = root or Path.cwd()
        runs = (base / self.project.runs_dir).resolve()
        corpus_pdf = (base / self.corpus.pdf_dir).resolve()
        corpus_chunks = (base / self.corpus.chunks_dir).resolve()
        retrieval_index = (base / self.retrieval.index_dir).resolve()
        return Paths(
            root=base.resolve(),
            runs=runs,
            corpus_pdf=corpus_pdf,
            corpus_chunks=corpus_chunks,
            retrieval_index=retrieval_index,
        )

    def dump_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict for manifest output."""
        return self.model_dump(mode="json", by_alias=True)


def load_yaml_config(path: Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def save_yaml_config(config: Dict[str, Any], path: Path) -> None:
    """Persist configuration to a YAML file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def merge_overrides(config: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Merge key=value style overrides into an existing config dictionary."""
    merged = dict(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override '{override}'. Expected key=value.")
        key, value = override.split("=", 1)
        nested = merged
        parts = key.split(".")
        for part in parts[:-1]:
            nested = nested.setdefault(part, {})
            if not isinstance(nested, dict):
                raise ValueError(f"Cannot override non-mapping key '{key}'.")
        nested[parts[-1]] = yaml.safe_load(value)
    return merged


def load_config(
    config_path: Optional[Path],
    defaults_path: Path,
    overrides: Optional[Iterable[str]] = None,
) -> AbxConfig:
    """Load configuration from defaults, override with file and CLI overrides."""
    defaults = load_yaml_config(defaults_path)
    base_config: Dict[str, Any] = defaults

    if config_path and config_path.exists():
        from_file = load_yaml_config(config_path)
        base_config = deep_merge_dicts(base_config, from_file)

    if overrides:
        base_config = merge_overrides(base_config, overrides)

    try:
        return AbxConfig.model_validate(base_config)
    except ValidationError as exc:
        raise ValueError(f"Configuration invalid: {exc}") from exc


def deep_merge_dicts(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries."""
    result: Dict[str, Any] = dict(a)
    for key, value in b.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge_dicts(result[key], value)
        else:
            result[key] = value
    return result
