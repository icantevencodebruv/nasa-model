"""General IO helpers for deterministic pipeline stages."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Iterator, Sequence, Tuple, TypeVar

T = TypeVar("T")


def read_jsonl(path: Path) -> Iterator[dict]:
    """Yield JSON objects from a `.jsonl` file."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl_atomic(path: Path, rows: Iterable[dict]) -> None:
    """Write rows to JSONL atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False))
                handle.write("\n")
        tmp_path.replace(path)
    finally:
        if tmp_path.exists() and tmp_path != path:
            tmp_path.unlink(missing_ok=True)


def write_text_atomic(path: Path, text: str) -> None:
    """Write text file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists() and tmp_path != path:
            tmp_path.unlink(missing_ok=True)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write binary data atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists() and tmp_path != path:
            tmp_path.unlink(missing_ok=True)


def batch_iter(iterable: Sequence[T], size: int) -> Iterator[Tuple[int, Sequence[T]]]:
    """Yield (start_index, batch) pairs from a sequence."""
    for idx in range(0, len(iterable), size):
        yield idx, iterable[idx : idx + size]
