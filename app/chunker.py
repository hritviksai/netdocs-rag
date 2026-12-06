"""Document chunkers for Markdown (.md), plain text (.txt), and PDF (.pdf) files."""

from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentChunk:
    """A single indexed text chunk with source metadata."""

    source: str
    section: str
    text: str


def _split_long_section(
    header_prefix: str,
    body: str,
    source: str,
    section_title: str,
    max_chars: int,
    overlap: int,
) -> list[DocumentChunk]:
    """Slice oversized sections with character overlap while keeping header context."""
    step = max(max_chars - overlap, 1)
    chunks: list[DocumentChunk] = []
    start = 0
    while start < len(body):
        part = body[start : start + max_chars].strip()
        if part:
            chunks.append(
                DocumentChunk(
                    source=source,
                    section=section_title,
                    text=f"{header_prefix}{part}",
                )
            )
        start += step
    return chunks


def chunk_markdown(
    text: str,
    source: str,
    max_chars: int = 900,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Split a Markdown document by '##' headings, preserving document and section titles."""
    doc_title = ""
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in text.splitlines():
        if line.startswith("# ") and not doc_title:
            doc_title = line[2:].strip()
            continue
        if line.startswith("## "):
            if "\n".join(current_lines).strip():
                sections.append((current_heading, current_lines))
            current_heading = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    if "\n".join(current_lines).strip():
        sections.append((current_heading, current_lines))

    chunks: list[DocumentChunk] = []
    for section_title, body_lines in sections:
        header_prefix = (
            f"[{doc_title} > {section_title}]\n"
            if doc_title
            else f"[{section_title}]\n"
        )
        body = "\n".join(body_lines).strip()
        full_text = f"{header_prefix}{body}"

        if len(full_text) <= max_chars:
            chunks.append(
                DocumentChunk(source=source, section=section_title, text=full_text)
            )
        else:
            chunks.extend(
                _split_long_section(
                    header_prefix, body, source, section_title, max_chars, overlap
                )
            )

    return chunks


def chunk_plain_text(
    text: str,
    source: str,
    max_chars: int = 900,
    overlap: int = 100,
    section_title: str = "Document",
) -> list[DocumentChunk]:
    """Chunk plain text (from .txt or a PDF page) with header context and overlap."""
    body = text.strip()
    if not body:
        return []

    header_prefix = f"[{source} > {section_title}]\n"
    full_text = f"{header_prefix}{body}"
    if len(full_text) <= max_chars:
        return [DocumentChunk(source=source, section=section_title, text=full_text)]

    return _split_long_section(
        header_prefix, body, source, section_title, max_chars, overlap
    )


def load_pdf_file(
    path: Path,
    max_chars: int = 900,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Extract text page-by-page from a PDF and chunk each page cleanly."""
    reader = PdfReader(str(path))
    chunks: list[DocumentChunk] = []
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        chunks.extend(
            chunk_plain_text(
                page_text,
                source=path.name,
                max_chars=max_chars,
                overlap=overlap,
                section_title=f"Page {page_num}",
            )
        )
    return chunks


SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def load_documents_dir(
    docs_dir: Path,
    max_chars: int = 900,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Load and chunk all .md, .txt, and .pdf files inside docs_dir sorted by filename."""
    chunks: list[DocumentChunk] = []
    for path in sorted(docs_dir.iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext == ".md":
            raw = path.read_text(encoding="utf-8", errors="replace")
            chunks.extend(
                chunk_markdown(raw, source=path.name, max_chars=max_chars, overlap=overlap)
            )
        elif ext == ".txt":
            raw = path.read_text(encoding="utf-8", errors="replace")
            chunks.extend(
                chunk_plain_text(raw, source=path.name, max_chars=max_chars, overlap=overlap)
            )
        elif ext == ".pdf":
            chunks.extend(
                load_pdf_file(path, max_chars=max_chars, overlap=overlap)
            )
    return chunks


# Keep backwards-compatible alias
load_markdown_dir = load_documents_dir
