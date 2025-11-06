import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

try:
    from pypdf import PdfReader  # type: ignore
except ImportError:
    PdfReader = None  # type: ignore

try:
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTTextContainer
except ImportError:
    extract_pages = None  # type: ignore
    LTTextContainer = None  # type: ignore


class ExtractionError(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract PDF pages into overlapping text chunks and write JSON metadata."
    )
    parser.add_argument("--root", type=Path, default=Path("corpus"), help="Root directory to scan for PDFs.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("corpus/chunks/metadata.jsonl"),
        help="Path to the JSONL output file.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("corpus/chunks/metadata.json"),
        help="Path to the consolidated JSON output file.",
    )
    parser.add_argument("--size", type=int, default=1200, help="Chunk size in characters.")
    parser.add_argument("--overlap", type=int, default=200, help="Chunk overlap in characters.")
    args = parser.parse_args()

    if args.size <= 0:
        parser.error("--size must be a positive integer")
    if args.overlap < 0:
        parser.error("--overlap must be non-negative")
    if args.overlap >= args.size:
        parser.error("--overlap must be smaller than --size")

    return args


def find_pdfs(root: Path) -> List[Path]:
    if not root.exists():
        logging.warning("Root path %s does not exist.", root)
        return []
    return sorted(path for path in root.rglob("*.pdf") if path.is_file())


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "document"


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, size: int, overlap: int) -> Iterator[str]:
    if not text:
        return
    step = size - overlap
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        yield text[start:end]
        if end == length:
            break
        start += step


def _iter_with_pypdf(path: Path) -> Iterator[Tuple[int, str]]:
    if PdfReader is None:
        raise ExtractionError("pypdf is not available")
    reader = PdfReader(str(path))
    pages = getattr(reader, "pages", [])
    for index, page in enumerate(pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            logging.error("pypdf failed on %s page %d: %s", path, index, exc)
            continue
        yield index, text


def _iter_with_pdfminer(path: Path) -> Iterator[Tuple[int, str]]:
    if extract_pages is None or LTTextContainer is None:
        raise ExtractionError("pdfminer.six is not available")
    for index, layout in enumerate(extract_pages(str(path)), start=1):
        try:
            texts = [element.get_text() for element in layout if isinstance(element, LTTextContainer)]
        except Exception as exc:  # noqa: BLE001
            logging.error("pdfminer failed on %s page %d: %s", path, index, exc)
            continue
        yield index, "".join(texts)


def iter_pdf_pages(path: Path) -> Iterator[Tuple[int, str]]:
    errors: List[str] = []
    if PdfReader is not None:
        try:
            yield from _iter_with_pypdf(path)
            return
        except ExtractionError:
            pass
        except Exception as exc:  # noqa: BLE001
            errors.append(f"pypdf: {exc}")
            logging.error("pypdf failed for %s: %s", path, exc)
    if extract_pages is not None and LTTextContainer is not None:
        try:
            yield from _iter_with_pdfminer(path)
            return
        except ExtractionError:
            pass
        except Exception as exc:  # noqa: BLE001
            errors.append(f"pdfminer.six: {exc}")
            logging.error("pdfminer.six failed for %s: %s", path, exc)
    if not errors:
        errors.append("no extraction libraries available")
        logging.error("No PDF extraction libraries available for %s", path)
    raise ExtractionError("; ".join(errors))


def write_outputs(records: List[Dict[str, object]], jsonl_path: Path, json_path: Path) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        for record in records:
            jsonl_file.write(json.dumps(record, ensure_ascii=False))
            jsonl_file.write("\n")
    with json_path.open("w", encoding="utf-8") as json_file:
        json.dump(records, json_file, ensure_ascii=False, indent=2)
        json_file.write("\n")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pdf_files = find_pdfs(args.root)
    records: List[Dict[str, object]] = []
    processed_documents = 0
    total_chunks = 0

    for pdf_path in pdf_files:
        processed_documents += 1
        logging.info("Processing %s", pdf_path)
        slug = slugify(pdf_path.stem)
        try:
            for page_number, page_text in iter_pdf_pages(pdf_path):
                normalized = normalize_whitespace(page_text)
                if not normalized:
                    continue
                for chunk_index, chunk in enumerate(chunk_text(normalized, args.size, args.overlap)):
                    chunk_id = f"{slug}_p{page_number}_c{chunk_index}"
                    record: Dict[str, object] = {
                        "chunk_id": chunk_id,
                        "doc_id": pdf_path.name,
                        "page": page_number,
                        "text": chunk,
                    }
                    records.append(record)
                    total_chunks += 1
        except ExtractionError as exc:
            logging.error("Failed to extract %s: %s", pdf_path, exc)
            continue

    write_outputs(records, args.out, args.json_out)

    if not pdf_files:
        print(f"No PDF files found under {args.root}", file=sys.stderr)
    else:
        print(
            f"Wrote {total_chunks} chunks from {processed_documents} PDFs to {args.out} and {args.json_out}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
