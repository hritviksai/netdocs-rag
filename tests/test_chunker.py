"""Unit tests for the document chunkers (app/chunker.py)."""

from pathlib import Path

from app.chunker import chunk_markdown, chunk_plain_text, load_documents_dir


def test_empty_and_whitespace_files_return_no_chunks() -> None:
    assert chunk_markdown("", source="empty.md") == []
    assert chunk_markdown("   \n\n\t  \n", source="blank.md") == []
    assert chunk_markdown("# Title Only\n\n   ", source="title_only.md") == []


def test_splits_by_h2_headings_and_preserves_metadata() -> None:
    md = (
        "# Nginx Guide\n\n"
        "## 502 Bad Gateway\n"
        "Upstream server crashed.\n\n"
        "## 504 Gateway Timeout\n"
        "Increase proxy_read_timeout to 120s.\n"
    )
    chunks = chunk_markdown(md, source="nginx.md", max_chars=900, overlap=100)

    assert len(chunks) == 2
    assert chunks[0].source == "nginx.md"
    assert chunks[0].section == "502 Bad Gateway"
    assert "[Nginx Guide > 502 Bad Gateway]" in chunks[0].text
    assert "Upstream server crashed." in chunks[0].text

    assert chunks[1].source == "nginx.md"
    assert chunks[1].section == "504 Gateway Timeout"
    assert "[Nginx Guide > 504 Gateway Timeout]" in chunks[1].text
    assert "proxy_read_timeout" in chunks[1].text


def test_document_without_h2_uses_overview_section() -> None:
    md = "# Quick Note\n\nJust a short paragraph with no subheadings."
    chunks = chunk_markdown(md, source="note.md")

    assert len(chunks) == 1
    assert chunks[0].section == "Overview"
    assert "[Quick Note > Overview]" in chunks[0].text


def test_long_section_splits_with_character_overlap() -> None:
    # Build a 250-char body with distinct markers so we can verify overlap directly
    body = ("A" * 100) + "BOUNDARY_TOKEN_" + ("B" * 135)
    md = f"# Doc\n\n## Long Section\n{body}"

    chunks = chunk_markdown(md, source="long.md", max_chars=130, overlap=30)

    assert len(chunks) >= 3
    assert all(c.source == "long.md" for c in chunks)
    assert all(c.section == "Long Section" for c in chunks)
    assert all(c.text.startswith("[Doc > Long Section]\n") for c in chunks)

    # Strip the repeated header prefix and verify the tail of chunk 0 overlaps chunk 1
    prefix = "[Doc > Long Section]\n"
    part0 = chunks[0].text.removeprefix(prefix)
    part1 = chunks[1].text.removeprefix(prefix)
    assert part0[-30:] == part1[:30]


def test_plain_text_chunking_and_empty_input() -> None:
    assert chunk_plain_text("   \n ", source="empty.txt") == []
    chunks = chunk_plain_text("Hello world " * 25, source="notes.txt", max_chars=100, overlap=20)
    assert len(chunks) >= 3
    assert all(c.source == "notes.txt" for c in chunks)
    assert all(c.section == "Document" for c in chunks)


def test_load_documents_dir_reads_md_and_txt(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# Guide\n\n## Intro\nMarkdown content.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Plain text notes.", encoding="utf-8")
    (tmp_path / "ignore.png").write_bytes(b"not a doc")

    chunks = load_documents_dir(tmp_path)
    sources = [c.source for c in chunks]
    assert sources == ["a.md", "b.txt"]
