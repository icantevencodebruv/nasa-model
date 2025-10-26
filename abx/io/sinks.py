"""Artifact sinks for metrics and manifests."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping


def _ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    """Write JSON payload to disk."""
    _ensure_dir(path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write JSON Lines payload."""
    _ensure_dir(path)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            json.dump(row, handle, ensure_ascii=False)
            handle.write("\n")


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a CSV file from mapping rows."""
    rows = list(rows)
    if not rows:
        return
    _ensure_dir(path)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def serialize_payload(payload: Any) -> Any:
    """Convert dataclasses to dicts for serialization."""
    if is_dataclass(payload):
        return asdict(payload)
    if isinstance(payload, dict):
        return {k: serialize_payload(v) for k, v in payload.items()}
    if isinstance(payload, list):
        return [serialize_payload(v) for v in payload]
    return payload


def save_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    """Persist run manifest with consistent formatting."""
    write_json(path, serialize_payload(manifest))
