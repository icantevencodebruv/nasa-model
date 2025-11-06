"""PDF orchestration stages for the deterministic dataset pipeline."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from pdfminer.high_level import extract_pages
from pdfminer.layout import LAParams, LTChar, LTTextContainer

from .config import PipelineConfig, ResolvedPaths
from .io_utils import write_jsonl_atomic, write_text_atomic


class PipelineError(RuntimeError):
    """Raised for predictable pipeline failures."""


@dataclass(frozen=True)
class OCRStats:
    """Summary of OCR decisions for a single page."""

    page: int
    native_chars: int
    ocr_chars: int
    decision: str  # native | ocr_page | ocr_forced


def slugify(name: str) -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "document"


def _sanitize_text(value: str) -> str:
    cleaned = "".join(ch for ch in value if ch == "\t" or ch == "\n" or ch == "\r" or ord(ch) >= 32)
    return " ".join(cleaned.split())


def _pages_text(path: Path, laparams: LAParams | None = None) -> List[str]:
    texts: List[str] = []
    for layout in extract_pages(str(path), laparams=laparams or LAParams()):
        page_text: List[str] = []
        for element in layout:
            if isinstance(element, LTTextContainer):
                page_text.append(element.get_text())
        texts.append("".join(page_text))
    return texts


def _count_native_chars(text: str) -> int:
    return len(_sanitize_text(text))


def _ensure_ocr_binaries() -> None:
    if shutil.which("ocrmypdf") is None:
        raise PipelineError("ocrmypdf binary not found in PATH. Install OCRmyPDF first.")
    if shutil.which("tesseract") is None:
        raise PipelineError("tesseract binary not found in PATH. Install Tesseract OCR first.")


def _resolve_paths(config: PipelineConfig, root: Path | None = None) -> ResolvedPaths:
    paths = config.resolve_paths(root)
    paths.ocr_pdf_dir.mkdir(parents=True, exist_ok=True)
    return paths


def ocr_sandwich_pdfs(
    config: PipelineConfig,
    *,
    mode: str | None = None,
    dpi: int | None = None,
    lang: str | None = None,
    root: Path | None = None,
    subset: int | None = None,
) -> Dict[str, List[OCRStats]]:
    """Run OCRmyPDF to produce sandwich PDFs and stats."""
    _ensure_ocr_binaries()
    resolved = _resolve_paths(config, root)
    source_dir = resolved.raw_pdf_dir
    if not source_dir.exists():
        raise PipelineError(f"Raw PDF directory {source_dir} does not exist.")
    effective_mode = mode or config.ocr.mode
    effective_dpi = dpi or config.ocr.dpi
    effective_lang = lang or config.ocr.lang
    laparams = LAParams(char_margin=2.0, line_margin=0.5, word_margin=0.1)
    stats_map: Dict[str, List[OCRStats]] = {}
    pdf_paths = sorted(source_dir.glob("*.pdf"))
    if subset is not None and subset >= 0:
        pdf_paths = pdf_paths[:subset]
    for pdf_path in pdf_paths:
        doc_id = slugify(pdf_path.stem)
        auto_pdf = resolved.ocr_pdf_dir / f"{doc_id}.pdf"
        stats_path = resolved.ocr_pdf_dir / f"{doc_id}.ocr.json"
        fallback_pdf = resolved.ocr_pdf_dir / f"{doc_id}.forced.pdf"
        native_texts = _pages_text(pdf_path, laparams=laparams)
        native_counts = [_count_native_chars(text) for text in native_texts]
        use_auto = effective_mode in {"auto", "all"}
        if use_auto:
            auto_cmd = [
                "ocrmypdf",
                "--skip-text",
                "--optimize",
                "0",
                "--jobs",
                "1",
                "--output-type",
                "pdf",
                "--tesseract-timeout",
                "0",
                "--language",
                effective_lang,
                "--image-dpi",
                str(effective_dpi),
                str(pdf_path),
                str(auto_pdf),
            ]
            _run_command(auto_cmd, f"OCR (auto) failed for {pdf_path.name}")
        elif effective_mode == "none":
            auto_pdf.write_bytes(pdf_path.read_bytes())
        if effective_mode == "all":
            forced_cmd = [
                "ocrmypdf",
                "--force-ocr",
                "--optimize",
                "0",
                "--jobs",
                "1",
                "--output-type",
                "pdf",
                "--tesseract-timeout",
                "0",
                "--language",
                effective_lang,
                "--image-dpi",
                str(effective_dpi),
                str(pdf_path),
                str(fallback_pdf),
            ]
            _run_command(forced_cmd, f"OCR (forced) failed for {pdf_path.name}")
        ocr_texts = _pages_text(auto_pdf, laparams=laparams)
        page_stats: List[OCRStats] = []
        for index, (native_count, ocr_text) in enumerate(zip(native_counts, ocr_texts), start=1):
            ocr_count = _count_native_chars(ocr_text)
            decision = "native"
            if effective_mode == "none":
                decision = "native"
            elif effective_mode == "all":
                decision = "ocr_forced"
            elif effective_mode in {"auto", "all"}:
                threshold = config.ocr.page_text_threshold_chars
                if native_count < threshold:
                    decision = "ocr_page"
            page_stats.append(
                OCRStats(
                    page=index,
                    native_chars=native_count,
                    ocr_chars=ocr_count,
                    decision=decision,
                )
            )
        stats_map[doc_id] = page_stats
        write_text_atomic(
            stats_path,
            json.dumps([stat.__dict__ for stat in page_stats], indent=2),
        )
    return stats_map


def _run_command(cmd: Sequence[str], error_message: str) -> None:
    """Execute a subprocess command in a deterministic manner."""
    result = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise PipelineError(f"{error_message}: {result.stderr.strip()}")


def extract_native_channel(
    config: PipelineConfig,
    *,
    root: Path | None = None,
    subset: int | None = None,
) -> None:
    """Extract native text blocks using pdfminer."""
    resolved = config.resolve_paths(root)
    if not resolved.raw_pdf_dir.exists():
        raise PipelineError(f"Raw PDF directory {resolved.raw_pdf_dir} does not exist.")
    resolved.extract_dir.mkdir(parents=True, exist_ok=True)
    native_dir = resolved.extract_dir / "native"
    native_dir.mkdir(parents=True, exist_ok=True)
    laparams = LAParams(char_margin=2.0, line_margin=0.5, word_margin=0.1)
    pdf_paths = sorted(resolved.raw_pdf_dir.glob("*.pdf"))
    if subset is not None and subset >= 0:
        pdf_paths = pdf_paths[:subset]
    for pdf_path in pdf_paths:
        doc_id = slugify(pdf_path.stem)
        rows: List[dict] = []
        for page_index, layout in enumerate(extract_pages(str(pdf_path), laparams=laparams), start=1):
            blocks = _collect_blocks(layout)
            total_text = " ".join(block["text"] for block in blocks)
            rows.append(
                {
                    "doc_id": doc_id,
                    "page": page_index,
                    "blocks": blocks,
                    "char_len": len(total_text),
                    "source": "native",
                }
            )
        write_jsonl_atomic(native_dir / f"{doc_id}.jsonl", rows)


def _collect_blocks(layout) -> List[dict]:
    """Collect structured blocks from a PDF layout page."""
    containers = [
        element for element in layout if isinstance(element, LTTextContainer) and element.get_text().strip()
    ]
    ordered = sorted(containers, key=lambda elem: (-elem.y1, elem.x0))
    blocks: List[dict] = []
    for order, container in enumerate(ordered):
        text = _sanitize_text(container.get_text())
        if not text:
            continue
        bbox = {
            "x0": round(container.x0, 3),
            "y0": round(container.y0, 3),
            "x1": round(container.x1, 3),
            "y1": round(container.y1, 3),
        }
        char_metrics = _character_metrics(container)
        block_type = _infer_block_type(text, char_metrics)
        blocks.append(
            {
                "order": order,
                "type": block_type,
                "text": text,
                "bbox": bbox,
                "source": "native",
                "char_len": len(text),
            }
        )
    return blocks


def _character_metrics(container: LTTextContainer) -> Dict[str, float]:
    sizes: List[float] = []
    uppercase_ratio = 0.0
    total_chars = 0
    uppercase_chars = 0
    for element in container:
        if hasattr(element, "chars"):
            chars = getattr(element, "chars")
            for char in chars:
                if isinstance(char, LTChar):
                    sizes.append(char.size)
                    total_chars += 1
                    if char.get_text().isupper():
                        uppercase_chars += 1
    if total_chars:
        uppercase_ratio = uppercase_chars / total_chars
    size = sum(sizes) / len(sizes) if sizes else 0.0
    return {"font_size": size, "uppercase_ratio": uppercase_ratio}


def _infer_block_type(text: str, metrics: Dict[str, float]) -> str:
    stripped = text.strip()
    upper_ratio = metrics["uppercase_ratio"]
    font_size = metrics["font_size"]
    if stripped.lower().startswith(("figure", "table", "fig.", "tab.")):
        return "caption"
    if stripped.endswith(":") and len(stripped) <= 80:
        return "heading"
    if upper_ratio > 0.6 and len(stripped.split()) <= 8:
        return "heading"
    if font_size >= 12 and len(stripped.split()) <= 6:
        return "heading"
    if len(stripped) <= 140 and stripped.count(".") == 0 and upper_ratio > 0.5:
        return "heading"
    return "paragraph"


def extract_ocr_channel(
    config: PipelineConfig,
    stats_map: Dict[str, List[OCRStats]] | None = None,
    *,
    root: Path | None = None,
    subset: int | None = None,
) -> None:
    """Extract OCR text for pages that rely on OCR layer."""
    resolved = config.resolve_paths(root)
    if not resolved.ocr_pdf_dir.exists():
        raise PipelineError("OCR directory not found. Run 'abx pdf ocr' first.")
    ocr_dir = resolved.extract_dir / "ocr"
    ocr_dir.mkdir(parents=True, exist_ok=True)
    if stats_map is None:
        stats_map = _load_stats(resolved)
    laparams = LAParams(char_margin=2.0, line_margin=0.5, word_margin=0.1)
    pdf_paths = sorted(resolved.ocr_pdf_dir.glob("*.pdf"))
    if subset is not None and subset >= 0:
        pdf_paths = pdf_paths[:subset]
    for auto_pdf in pdf_paths:
        doc_id = auto_pdf.stem
        if doc_id not in stats_map:
            continue
        rows: List[dict] = []
        for page_index, layout in enumerate(extract_pages(str(auto_pdf), laparams=laparams), start=1):
            decision = stats_map[doc_id][page_index - 1].decision
            if decision == "native":
                continue
            blocks = _collect_blocks(layout)
            for block in blocks:
                block["source"] = decision
            rows.append(
                {
                    "doc_id": doc_id,
                    "page": page_index,
                    "blocks": blocks,
                    "char_len": sum(block["char_len"] for block in blocks),
                    "source": decision,
                }
            )
        write_jsonl_atomic(ocr_dir / f"{doc_id}.jsonl", rows)


def _load_stats(resolved: ResolvedPaths) -> Dict[str, List[OCRStats]]:
    stats_map: Dict[str, List[OCRStats]] = {}
    for stats_path in sorted(resolved.ocr_pdf_dir.glob("*.ocr.json")):
        data = json.loads(stats_path.read_text(encoding="utf-8"))
        doc_id = stats_path.name.removesuffix(".ocr.json")
        stats_map[doc_id] = [OCRStats(**entry) for entry in data]
    return stats_map


def fuse_channels(
    config: PipelineConfig,
    *,
    root: Path | None = None,
    subset: int | None = None,
) -> None:
    """Merge native and OCR extraction channels per page."""
    resolved = config.resolve_paths(root)
    fused_dir = resolved.fused_dir
    fused_dir.mkdir(parents=True, exist_ok=True)
    stats_map = _load_stats(resolved)
    native_dir = resolved.extract_dir / "native"
    ocr_dir = resolved.extract_dir / "ocr"
    native_files = sorted(native_dir.glob("*.jsonl"))
    if subset is not None and subset >= 0:
        native_files = native_files[:subset]
    for native_file in native_files:
        doc_id = native_file.stem
        native_rows = [json.loads(line) for line in native_file.read_text(encoding="utf-8").splitlines() if line]
        ocr_file = ocr_dir / f"{doc_id}.jsonl"
        ocr_rows = []
        if ocr_file.exists():
            ocr_rows = [
                json.loads(line) for line in ocr_file.read_text(encoding="utf-8").splitlines() if line
            ]
        ocr_lookup = {(row["page"]): row for row in ocr_rows}
        fused_rows: List[dict] = []
        for row in native_rows:
            page = row["page"]
            native_blocks = row["blocks"]
            decision = stats_map.get(doc_id, [])[page - 1].decision if doc_id in stats_map else "native"
            ocr_row = ocr_lookup.get(page)
            used = "native"
            blocks = native_blocks
            source_mix = ["native"]
            if decision in {"ocr_page", "ocr_forced"} and ocr_row:
                if row["char_len"] == 0:
                    blocks = ocr_row["blocks"]
                    used = "ocr"
                    source_mix = [ocr_row["source"]]
                else:
                    blocks = native_blocks + ocr_row["blocks"]
                    used = "both"
                    source_mix = ["native", ocr_row["source"]]
            fused_rows.append(
                {
                    "doc_id": doc_id,
                    "page": page,
                    "blocks": blocks,
                    "used": used,
                    "source_mix": source_mix,
                    "char_len": sum(block["char_len"] for block in blocks),
                }
            )
        write_jsonl_atomic(fused_dir / f"{doc_id}.jsonl", fused_rows)


def chunk_fused_corpus(
    config: PipelineConfig,
    *,
    root: Path | None = None,
    subset: int | None = None,
) -> List[dict]:
    """Chunk fused blocks deterministically."""
    resolved = config.resolve_paths(root)
    fused_dir = resolved.fused_dir
    chunk_dir = resolved.chunks_dir
    chunk_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = chunk_dir / "metadata.jsonl"
    if not fused_dir.exists():
        raise PipelineError("Fused corpus not found. Run 'abx pdf fuse' first.")
    rows: List[dict] = []
    fused_files = sorted(fused_dir.glob("*.jsonl"))
    if subset is not None and subset >= 0:
        fused_files = fused_files[:subset]
    for fused_file in fused_files:
        doc_id = fused_file.stem
        page_rows = [
            json.loads(line) for line in fused_file.read_text(encoding="utf-8").splitlines() if line
        ]
        for page_row in page_rows:
            page = page_row["page"]
            blocks = page_row["blocks"]
            rows.extend(_chunk_page(doc_id, page, blocks, config.chunk))
    write_jsonl_atomic(metadata_path, rows)
    sample_rows = rows[:10]
    write_jsonl_atomic(chunk_dir / "sample_metadata.jsonl", sample_rows)
    if not rows:
        raise PipelineError("No chunks generated; verify fused corpus inputs.")
    return rows


def _chunk_page(doc_id: str, page: int, blocks: Sequence[dict], cfg) -> List[dict]:
    """Create deterministic chunks for a single page."""
    results: List[dict] = []
    chunk_index = 0
    buffer_blocks: List[dict] = []
    buffer_text = ""
    size = cfg.size
    overlap = cfg.overlap
    protect_captions = cfg.protect_captions

    def flush_buffer(non_overlap: bool = True) -> None:
        nonlocal buffer_blocks, buffer_text, chunk_index
        if not buffer_blocks or not buffer_text:
            return
        results.append(_build_chunk(doc_id, page, chunk_index, buffer_blocks, buffer_text))
        chunk_index += 1
        if overlap > 0 and non_overlap and len(buffer_text) > overlap:
            tail = buffer_text[-overlap:]
            buffer_blocks = [
                {
                    "text": tail,
                    "type": "overlap",
                    "source": buffer_blocks[-1].get("source", "native"),
                    "char_len": len(tail),
                }
            ]
            buffer_text = tail
        else:
            buffer_blocks = []
            buffer_text = ""

    for block in blocks:
        text = block["text"]
        if protect_captions and block["type"] == "caption":
            flush_buffer()
            caption_chunk = _build_chunk(doc_id, page, chunk_index, [block], text)
            results.append(caption_chunk)
            chunk_index += 1
            continue
        candidate_len = len(buffer_text) + len(text) + (1 if buffer_text else 0)
        if candidate_len > size and buffer_blocks:
            flush_buffer()
        if buffer_text:
            buffer_text = f"{buffer_text} {text}"
        else:
            buffer_text = text
        buffer_blocks.append(block)
        if len(buffer_text) >= size:
            flush_buffer()
    flush_buffer(non_overlap=False)
    return results


def _build_chunk(doc_id: str, page: int, index: int, blocks: List[dict], text: str) -> dict:
    chunk_id = f"{slugify(doc_id)}_p{page}_c{index}"
    block_types = sorted({block.get("type", "paragraph") for block in blocks})
    sources = sorted({block.get("source", "native") for block in blocks})
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "page": page,
        "text": text,
        "char_len": len(text),
        "block_types": block_types,
        "source_mix": sources,
        "sha1": sha1(text.encode("utf-8")).hexdigest(),
    }
