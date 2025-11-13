"""Pipeline configuration models and helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field


DEFAULT_CONFIG_PATH = Path("datasets.yaml")


class ProjectConfig(BaseModel):
    """Project-wide defaults for deterministic runs."""

    seed: int = 1337


class PathConfig(BaseModel):
    """Configurable filesystem locations for pipeline artifacts."""

    raw_pdf_dir: Path = Path("corpus/raw")
    ocr_pdf_dir: Path = Path("corpus/ocr")
    extract_dir: Path = Path("corpus/extract")
    fused_dir: Path = Path("corpus/fused")
    chunks_dir: Path = Path("corpus/chunks")
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")
    runs_dir: Path = Path("runs")


class OCRConfig(BaseModel):
    """Options for OCR sandwich generation."""

    mode: Literal["auto", "all", "none"] = "auto"
    dpi: int = 300
    lang: str = "eng"
    page_text_threshold_chars: int = 20
    zone_detection: bool = True


class FusionConfig(BaseModel):
    """Fusion policy options for combining native and OCR text."""

    policy: Literal["prefer_native"] = "prefer_native"
    tie_break: Literal["cleaner_string"] = "cleaner_string"


class ChunkConfig(BaseModel):
    """Chunking policy for fused corpus."""

    size: int = 1200
    overlap: int = 200
    protect_captions: bool = True


class SchemaConfig(BaseModel):
    """Dataset schema and split behaviour."""

    type: Literal["sft_qa", "chat"] = "sft_qa"
    max_seq_len: int = 2048
    split: str = "90/10"
    disjoint_by_doc_id: bool = True


class GateConfig(BaseModel):
    """Audit gate enforcement switches."""

    caption_coverage: float = 1.0
    enforce_coverage: bool = True
    enforce_cleanliness: bool = True
    enforce_token_fit: bool = True
    enforce_disjoint_splits: bool = True
    enforce_determinism: bool = True


class TrainerConfig(BaseModel):
    """Tiny training loop configuration."""

    tiny_steps: int = 100
    checkpoint_every: int = 25
    seed: int = 1337
    mps_probe: bool = True
    mps_dtype: Literal["bfloat16", "float32"] = "bfloat16"
    dataloader: Dict[str, Any] = Field(
        default_factory=lambda: {"num_workers": 0, "persistent_workers": False}
    )


class TeacherConfig(BaseModel):
    """Offline teacher generation settings."""

    engine: Literal["llama.cpp", "stub"] = "llama.cpp"
    model_path: Path = Path("models/student/llama3.1-8b-instruct-q4_k_m.gguf")
    binary_path: Optional[Path] = None
    adapter_path: Optional[Path] = None
    seed: int = 0
    ctx_window: int = Field(4096, alias="n_ctx")
    n_gpu_layers: int = 1
    max_tokens: int = 160
    temperature: float = 0.0
    top_p: float = 0.95
    repeat_penalty: float = 1.10
    stop: List[str] = Field(default_factory=lambda: ["</s>", "###", "User:", "Assistant:"])
    timeout_seconds: int = 90
    max_retries: int = 2


class StudentConfig(BaseModel):
    """Student inference configuration for eval + compare stages."""

    engine: Literal["llama.cpp", "torch"] = "llama.cpp"
    model_path: Path = Path("models/llama3.1-8b-instruct-q4_k_m.gguf")
    binary_path: Optional[Path] = None
    adapter_path: Optional[Path] = None
    base_hf_repo: Optional[str] = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    export_quant: Optional[str] = "Q4_K_M"
    seed: int = 0
    ctx_window: int = Field(4096, alias="n_ctx")
    n_gpu_layers: int = 1
    max_tokens: int = 160
    temperature: float = 0.1
    top_p: float = 0.95
    repeat_penalty: float = 1.10
    stop: List[str] = Field(default_factory=lambda: ["</s>", "###", "User:", "Assistant:"])
    timeout_seconds: int = 36000
    max_retries: int = 1


class DistillConfig(BaseModel):
    """Teacher-student distillation settings and gates."""

    prompt_template: str = (
        "You are a NASA technical writer. Read the CONTEXT and produce a clear,\n"
        "self-contained answer (2-4 sentences) that explains the key idea for a lay-but-curious audience.\n"
        "Do not mention \"figure\", \"table\", page numbers, or captions. Do not quote verbatim.\n"
        "Use consistent units and expand acronyms on first use.\n"
        "CONTEXT:\n{{CONTEXT}}"
    )
    min_answer_chars: int = 80
    max_answer_chars: int = 700
    forbid_prefixes: List[str] = Field(default_factory=lambda: ["Figure", "Table"])
    overlap_lcs_max: float = 0.55
    overlap_ngram_max: float = 0.70
    requeue_limit: int = 200
    max_per_doc: int = 200


class DatasetQualityConfig(BaseModel):
    """Dataset-level quality gates for distilled answers."""

    min_answer_chars: int = 80
    min_prefix_chars: int = 2
    max_overlap_ratio: float = 0.55


class ModelTrainingConfig(BaseModel):
    """Shared training schedule for deterministic trainers."""

    max_steps: Optional[int] = None
    batch_size: int = 2
    lr: float = 3e-4
    save_every: int = 25
    eval_every: int = 100


class ModelConfig(BaseModel):
    """Model-level knobs surfaced to trainers."""

    training: ModelTrainingConfig = Field(default_factory=ModelTrainingConfig)


class TuningConfig(BaseModel):
    """LoRA fine-tuning configuration."""

    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    method: str = "lora"
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: Optional[List[str]] = Field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    lr: float = 5e-5
    epochs: int = 1
    microbatch_size: int = 1
    grad_accum_steps: int = 16
    val_split: float = 0.05
    early_stop_patience: int = 2
    save_every: int = 500


class PipelineConfig(BaseModel):
    """Composite configuration for the deterministic pipeline."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathConfig = Field(default_factory=PathConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    chunk: ChunkConfig = Field(default_factory=ChunkConfig)
    schema_cfg: SchemaConfig = Field(default_factory=SchemaConfig, alias="schema")
    gates: GateConfig = Field(default_factory=GateConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    student: StudentConfig = Field(default_factory=StudentConfig)
    distill: DistillConfig = Field(default_factory=DistillConfig)
    dataset_quality: DatasetQualityConfig = Field(default_factory=DatasetQualityConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    model_config = {"populate_by_name": True}

    def resolve_paths(self, root: Optional[Path] = None) -> "ResolvedPaths":
        base = (root or Path.cwd()).resolve()
        return ResolvedPaths(
            root=base,
            raw_pdf_dir=(base / self.paths.raw_pdf_dir).resolve(),
            ocr_pdf_dir=(base / self.paths.ocr_pdf_dir).resolve(),
            extract_dir=(base / self.paths.extract_dir).resolve(),
            fused_dir=(base / self.paths.fused_dir).resolve(),
            chunks_dir=(base / self.paths.chunks_dir).resolve(),
            data_dir=(base / self.paths.data_dir).resolve(),
            reports_dir=(base / self.paths.reports_dir).resolve(),
            runs_dir=(base / self.paths.runs_dir).resolve(),
        )


@dataclass(frozen=True)
class ResolvedPaths:
    """Resolved absolute paths for pipeline stages."""

    root: Path
    raw_pdf_dir: Path
    ocr_pdf_dir: Path
    extract_dir: Path
    fused_dir: Path
    chunks_dir: Path
    data_dir: Path
    reports_dir: Path
    runs_dir: Path


def _default_config_dict() -> Dict[str, Any]:
    """Return default configuration dictionary."""
    return PipelineConfig().model_dump(mode="json", by_alias=True)


def load_pipeline_config(path: Optional[Path] = None) -> PipelineConfig:
    """Load pipeline config, writing defaults if file missing."""
    cfg_path = path or DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        with cfg_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(_default_config_dict(), handle, sort_keys=False)
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return PipelineConfig.model_validate(data)
