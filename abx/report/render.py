"""PDF reporting using ReportLab."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Sequence

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from abx.eval.compare import ComparisonSummary
from abx.eval.types import EvalRunArtifacts, NicheSampleResult


def _doc_template(output_path: Path) -> SimpleDocTemplate:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        title="SpaceQA ABX Report",
        author="SpaceQA Artemis ABX",
    )


def build_eval_report(
    output_path: Path,
    title: str,
    run_info: Dict[str, str],
    artifacts: EvalRunArtifacts,
    figure_paths: Dict[str, Path],
    example_count: int = 5,
) -> None:
    """Render Base or Finetuned evaluation report."""
    doc = _doc_template(output_path)
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    title_style = styles["Heading1"]
    section_style = styles["Heading2"]

    elements = [
        Paragraph(title, title_style),
        Spacer(1, 0.2 * inch),
        Paragraph(
            "This report captures benchmarking results for the SpaceQA Artemis pipeline.",
            body,
        ),
        Spacer(1, 0.2 * inch),
    ]

    elements.extend(_build_run_info(run_info, body))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("General Benchmarks", section_style))
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(_general_metrics_table(artifacts, body))
    if "general" in figure_paths:
        elements.append(Spacer(1, 0.1 * inch))
        elements.append(Image(str(figure_paths["general"]), width=6 * inch, height=4 * inch))

    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph("SpaceQA Metrics", section_style))
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(_spaceqa_metrics_table(artifacts, body))
    if "spaceqa" in figure_paths:
        elements.append(Spacer(1, 0.1 * inch))
        elements.append(Image(str(figure_paths["spaceqa"]), width=4.5 * inch, height=4 * inch))

    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph("Qualitative Examples", section_style))
    elements.append(Spacer(1, 0.1 * inch))
    elements.extend(_spaceqa_examples(artifacts.niche.samples, example_count, body))

    doc.build(elements)


def build_comparison_report(
    output_path: Path,
    title: str,
    run_info: Dict[str, str],
    comparison: ComparisonSummary,
    figure_path: Path | None = None,
) -> None:
    """Render comparison deltas and statistics."""
    doc = _doc_template(output_path)
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    title_style = styles["Heading1"]
    section_style = styles["Heading2"]

    elements = [
        Paragraph(title, title_style),
        Spacer(1, 0.2 * inch),
        Paragraph("Comparison between base and fine-tuned runs.", body),
        Spacer(1, 0.2 * inch),
    ]
    elements.extend(_build_run_info(run_info, body))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("General Benchmarks", section_style))
    elements.append(_comparison_table(comparison.general.values(), body))
    elements.append(Spacer(1, 0.2 * inch))
    elements.append(Paragraph("SpaceQA Metrics", section_style))
    elements.append(_comparison_table(comparison.niche.values(), body))
    if figure_path:
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(Image(str(figure_path), width=6 * inch, height=4 * inch))

    doc.build(elements)


def _build_run_info(
    run_info: Dict[str, str],
    style: ParagraphStyle,
) -> Sequence:
    rows = [[key.replace("_", " ").title(), value] for key, value in run_info.items()]
    table = Table(rows, colWidths=[2.5 * inch, 3.5 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ]
        )
    )
    return [table]


def _general_metrics_table(artifacts: EvalRunArtifacts, style: ParagraphStyle) -> Table:
    header = ["Task", "Accuracy", "Avg Latency (s)", "Prompt Tokens", "Completion Tokens"]
    rows = [
        [
            metric.task,
            f"{metric.accuracy:.3f}",
            f"{metric.avg_latency:.2f}",
            f"{metric.avg_prompt_tokens:.1f}",
            f"{metric.avg_completion_tokens:.1f}",
        ]
        for metric in artifacts.general.task_metrics
    ]
    table = Table([header] + rows, hAlign="LEFT")
    table.setStyle(_default_table_style())
    return table


def _spaceqa_metrics_table(artifacts: EvalRunArtifacts, style: ParagraphStyle) -> Table:
    metrics = artifacts.niche.metrics
    header = ["Metric", "Score"]
    rows = [
        ["Exact Match", f"{metrics.em:.3f}"],
        ["Token F1", f"{metrics.f1:.3f}"],
        ["Avg Latency (s)", f"{metrics.avg_latency:.2f}"],
        ["Prompt Tokens", f"{metrics.avg_prompt_tokens:.1f}"],
        ["Completion Tokens", f"{metrics.avg_completion_tokens:.1f}"],
    ]
    table = Table([header] + rows, hAlign="LEFT")
    table.setStyle(_default_table_style())
    return table


def _spaceqa_examples(
    samples: Sequence[NicheSampleResult],
    example_count: int,
    style: ParagraphStyle,
) -> Sequence:
    elements = []
    for sample in samples[:example_count]:
        elements.append(
            Paragraph(f"<b>Question:</b> {sample.question}", style=style)
        )
        elements.append(
            Paragraph(f"<b>Reference:</b> {sample.reference}", style=style)
        )
        elements.append(
            Paragraph(f"<b>Prediction:</b> {sample.prediction}", style=style)
        )
        if sample.retrieval_chunks:
            elements.append(
                Paragraph(
                    "<b>Context:</b> " + " | ".join(sample.retrieval_chunks[:2]),
                    style=style,
                )
            )
        elements.append(
            Paragraph(
                f"<b>Metrics:</b> EM={sample.em:.1f} F1={sample.f1:.1f}",
                style=style,
            )
        )
        elements.append(Spacer(1, 0.15 * inch))
    return elements


def _comparison_table(metrics: Iterable, style: ParagraphStyle) -> Table:
    header = ["Metric", "Base", "Tuned", "Delta", "95% CI", "p-value", "N"]
    rows = [
        [
            metric.metric,
            f"{metric.base:.3f}",
            f"{metric.tuned:.3f}",
            f"{metric.delta:.3f}",
            f"[{metric.ci_low:.3f}, {metric.ci_high:.3f}]",
            f"{metric.p_value:.3f}",
            str(metric.n),
        ]
        for metric in metrics
    ]
    table = Table([header] + rows, hAlign="LEFT")
    table.setStyle(_default_table_style())
    return table


def _default_table_style() -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ]
    )
