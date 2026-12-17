'''Phase 1 tests: metadata, Markdown stripping, cleaning, loading and JSONL round-trip.'''

from pathlib import Path

import pytest

from rag.ingestion import (
    KNOWLEDGE_BASE_DIR,
    collapse_whitespace,
    load_directory,
    load_documents,
    load_markdown,
    make_doc_id,
    markdown_to_text,
    normalize_unicode,
    parse_date,
    parse_front_matter,
    save_documents,
)


# ---------------------------------------------------------------- metadata
def test_parse_front_matter():
    meta, body = parse_front_matter("---\ntitle: Mules\ndate: 2024-01-01\n---\n# Body\n")
    assert meta == {"title": "Mules", "date": "2024-01-01"}
    assert body == "# Body\n"


def test_parse_front_matter_value_with_colon():
    meta, _ = parse_front_matter("---\nsource: RBI: circular 2017\n---\n")
    assert meta["source"] == "RBI: circular 2017"     # split on the FIRST colon only


def test_parse_front_matter_absent():
    assert parse_front_matter("# Just text") == ({}, "# Just text")


@pytest.mark.parametrize("raw, expected", [
    ("2024-01-15", "2024-01-15"),
    ("2024-01-15T09:30:00Z", "2024-01-15"),
    ("15/01/2024", "2024-01-15"),
    ("January 15, 2024", "2024-01-15"),
    ("15 January 2024", "2024-01-15"),
    ("not a date", None),
    (None, None),
])
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


def test_doc_id_is_stable_and_file_specific():
    assert make_doc_id("a.md") == make_doc_id("a.md")
    assert make_doc_id("a.md") != make_doc_id("b.md")


# ---------------------------------------------------------------- cleaning
def test_normalize_unicode_fixes_ligatures_quotes_and_invisible_chars():
    raw = "\ufb01nancial\u00a0fraud \u201cmule\u201d customer\u2019s\u200b"
    assert normalize_unicode(raw) == 'financial fraud "mule" customer\'s'


def test_collapse_whitespace_keeps_paragraph_breaks():
    raw = "Para  one\tline.\n\n\n\n   Para two.  \r\n"
    assert collapse_whitespace(raw) == "Para one line.\n\nPara two."


def test_markdown_to_text_strips_syntax_but_keeps_words():
    md = "## Heading\nSee [RBI site](https://rbi.org.in) and **bold** *italic* `code`."
    assert markdown_to_text(md) == "Heading\nSee RBI site and bold italic code."


def test_markdown_to_text_tables():
    text = markdown_to_text("| Report | Trigger |\n|---|---|\n| CTR | Cash above 10 lakh |")
    assert "CTR | Cash above 10 lakh" in text
    assert "---" not in text


def test_markdown_to_text_keeps_snake_case_and_math_stars():
    assert markdown_to_text("use doc_id and 2 * 3") == "use doc_id and 2 * 3"


# ---------------------------------------------------------------- loading
def test_load_markdown_builds_document(tmp_path: Path):
    path = tmp_path / "note.md"
    path.write_text("---\ntitle: Test Note\ndate: 06/07/2017\nsource: RBI\ncategory: aml\n---\n"
                    "# Heading\nSome **text**.\n", encoding="utf-8")
    doc = load_markdown(path)
    assert doc.title == "Test Note"
    assert doc.date == "2017-07-06"
    assert doc.source == "note.md"
    assert doc.metadata == {"category": "aml", "origin": "RBI"}
    assert doc.text == "Heading\nSome text."


def test_load_markdown_title_falls_back_to_heading_then_filename(tmp_path: Path):
    (tmp_path / "a.md").write_text("# From Heading\nbody", encoding="utf-8")
    (tmp_path / "b_note.md").write_text("no heading here", encoding="utf-8")
    assert load_markdown(tmp_path / "a.md").title == "From Heading"
    assert load_markdown(tmp_path / "b_note.md").title == "b_note"


def test_load_directory_reads_only_markdown_and_survives_broken_file(tmp_path: Path):
    (tmp_path / "b.md").write_text("# B", encoding="utf-8")
    (tmp_path / "a.md").write_text("# A", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    (tmp_path / "broken.md").write_bytes(b"\xff\xfe not utf-8 \xff")
    docs = load_directory(tmp_path)
    assert [d.source for d in docs] == ["a.md", "b.md"]       # sorted; .txt + broken skipped


def test_real_knowledge_base_loads_cleanly():
    docs = load_directory(KNOWLEDGE_BASE_DIR)
    assert len(docs) == 8
    for doc in docs:
        assert doc.text and doc.title and doc.date, doc.source
        assert "**" not in doc.text and "\n#" not in doc.text, doc.source


def test_save_and_load_roundtrip(tmp_path: Path):
    docs = load_directory(KNOWLEDGE_BASE_DIR)
    out = save_documents(docs, tmp_path / "docs.jsonl")
    assert load_documents(out) == docs
