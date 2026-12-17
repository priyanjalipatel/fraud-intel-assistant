'''Phase 2 tests: recursive chunking, the Document -> Chunk conversion, and invariants.'''

import random
from pathlib import Path

import pytest

from rag.chunking import chunk_document, chunk_documents, load_chunks, recursive_spans, save_chunks
from rag.ingestion import KNOWLEDGE_BASE_DIR, Document, load_directory


def texts(text: str, spans) -> list[str]:
    return [text[s:e] for s, e in spans]


# ---------------------------------------------------------------- recursive splitting
def test_recursive_prefers_paragraph_boundaries():
    para1 = "Mule accounts receive stolen funds. " * 3      # ~108 chars
    para2 = "Banks file STRs with FIU-IND. " * 3            # ~90 chars
    text = para1.strip() + "\n\n" + para2.strip()
    chunks = texts(text, recursive_spans(text, chunk_size=150))
    assert chunks == [para1.strip(), para2.strip()]   # split exactly between paragraphs


def test_recursive_merges_small_lines_together():
    text = "Title\nShort line one.\nShort line two."
    assert texts(text, recursive_spans(text, chunk_size=100)) == [text]


def test_recursive_heading_starts_new_chunk():
    # regression: the heading used to be glued to the END of the previous chunk
    text = ("Intro paragraph about mules.\n\nHow mules are recruited\n\n"
            "- Fake job offers.\n- Account renting.")
    chunks = texts(text, recursive_spans(text, chunk_size=80))
    assert chunks == [
        "Intro paragraph about mules.",
        "How mules are recruited\n\n- Fake job offers.\n- Account renting.",
    ]


def test_recursive_title_stacks_with_first_section_heading():
    # regression: the document title used to become a tiny chunk on its own
    text = "Money Mules\n\nHow mules are recruited\n\nFake job offers lure students."
    assert texts(text, recursive_spans(text, chunk_size=200)) == [text]


def test_recursive_long_paragraph_falls_back_to_sentences():
    text = "One sentence about UPI fraud here. " * 10     # one paragraph, 350 chars
    for chunk in texts(text, recursive_spans(text, chunk_size=100)):
        assert len(chunk) <= 100
        assert chunk.endswith(".")                    # cut at '. ', not inside a sentence


def test_recursive_rejects_bad_chunk_size():
    with pytest.raises(ValueError):
        recursive_spans("some text", chunk_size=0)


def test_spans_match_text_and_respect_size_on_random_text():
    rng = random.Random(0)                            # seeded: the test is reproducible
    words = ["UPI", "mule", "fraud.", "Account", "\n", "\n\n", "e.g.", "Rs.", "500", "STR."]
    text = " ".join(rng.choice(words) for _ in range(600))
    spans = recursive_spans(text, chunk_size=200)

    assert spans, "no chunks produced"
    for s, e in spans:
        assert 0 <= s < e <= len(text)
        assert e - s <= 200
        assert text[s:e] == text[s:e].strip()         # no leading/trailing whitespace
    # every word of the text is inside some chunk (nothing silently dropped)
    covered = set()
    for s, e in spans:
        covered.update(range(s, e))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())


# ---------------------------------------------------------------- Document -> Chunk
def make_doc(text: str) -> Document:
    return Document(doc_id="abc123", text=text, source="note.md", title="Note",
                    date="2024-01-01", metadata={"category": "aml"})


def test_chunk_document_keeps_metadata_and_offsets():
    doc = make_doc("Mules move money fast. " * 80)
    chunks = chunk_document(doc, chunk_size=300)

    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        assert doc.text[c.start_char:c.end_char] == c.text
        assert (c.source, c.title, c.date) == ("note.md", "Note", "2024-01-01")
        assert c.metadata == {"category": "aml"}
    chunks[0].metadata["x"] = "y"
    assert "x" not in chunks[1].metadata              # each chunk owns its own dict


def test_real_corpus_and_roundtrip(tmp_path: Path):
    docs = load_directory(KNOWLEDGE_BASE_DIR)
    chunks = chunk_documents(docs)
    assert len(chunks) > len(docs)
    assert all(len(c.text) <= 800 for c in chunks)
    assert {c.doc_id for c in chunks} == {d.doc_id for d in docs}   # every doc got chunks
    assert load_chunks(save_chunks(chunks, tmp_path / "c.jsonl")) == chunks
