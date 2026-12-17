'''
Phase 2 - Chunking (recursive splitting by document structure).

Input : index_store/documents.jsonl   (Phase 1 output: one Document per Markdown file)
Output: index_store/chunks.jsonl      (many small Chunks, each with its metadata)

    Document (3,000 chars) ──► recursive_spans ──► Chunk 0 (≤800 chars) ─┐
                                                   Chunk 1              ├─► Phase 3: embeddings
                                                   Chunk 2 ...          ─┘

Split on paragraphs first, then lines, then sentences, then words, then glue small pieces
back together. Chunks follow the document's own structure, so sections stay whole.
(Fixed-size and sentence chunkers were compared on Day 1: recursive cut the fewest
sentences, 7% vs 28-78%. See docs/PROGRESS.md.)

The chunker returns SPANS: (start, end) character offsets into the document text, so
chunk.text == doc.text[start:end] always (easy to test, easy to highlight in a UI).

Run:  cd fraud_intel_app && uv run python -m rag.chunking
'''

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rag.ingestion import DOCUMENTS_FILE, INDEX_DIR, Document, load_documents

logger = logging.getLogger(__name__)

CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"
CHUNK_SIZE = 800                 # max characters per chunk (≈200 tokens)

Span = tuple[int, int]   # (start, end) character offsets, end exclusive, like Python slicing


# =============================================================================
# 1. The data model
# =============================================================================
@dataclass
class Chunk:
    """A piece of a Document small enough to embed and to put in an LLM prompt.

    It copies the parent document's metadata so every search hit can be cited on its own.
    """

    chunk_id: str               # "<doc_id>-<index>", e.g. "33db0846c2ee-002"
    doc_id: str
    chunk_index: int            # position inside the document (0, 1, 2, ...)
    text: str
    start_char: int             # doc.text[start_char:end_char] == text
    end_char: int
    source: str
    title: str
    date: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


# =============================================================================
# 2. Recursive splitting
# =============================================================================
SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")
#                              paragraph, line, sentence, word, character


def strip_span(text: str, start: int, end: int) -> Span | None:
    """Move start forward / end backward past whitespace. None if the span is blank."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _split_recursive(text: str, start: int, end: int, separators: tuple[str, ...],
                     chunk_size: int) -> list[Span]:
    """Split [start, end) into pieces <= chunk_size, using the coarsest separator that works."""
    if end - start <= chunk_size:
        return [(start, end)]
    if not separators or separators[0] == "":
        # nothing left to split on: hard cut
        return [(s, min(s + chunk_size, end)) for s in range(start, end, chunk_size)]

    sep, finer = separators[0], separators[1:]
    pieces: list[Span] = []
    pos = start
    while (idx := text.find(sep, pos, end)) != -1:
        pieces.append((pos, idx + len(sep)))     # keep the separator with the left piece
        pos = idx + len(sep)
    pieces.append((pos, end))

    if len(pieces) == 1:                         # separator not found: try the next, finer one
        return _split_recursive(text, start, end, finer, chunk_size)

    out: list[Span] = []
    for s, e in pieces:
        if e - s > chunk_size:
            out.extend(_split_recursive(text, s, e, finer, chunk_size))   # too big: go finer
        else:
            out.append((s, e))
    return out


def looks_like_heading(text: str, start: int, end: int) -> bool:
    """Heuristic: a short single line with no closing punctuation, not a list item.

    Markdown '#' markers were stripped in Phase 1, so we recognise headings by shape:
    "How mules are recruited" -> True ;  "- Fake job offers ..." / "A full sentence." -> False
    """
    seg = text[start:end].strip()
    return (
        0 < len(seg) <= 80
        and "\n" not in seg
        and seg[-1] not in ".!?:;,)\"'"
        and not seg.startswith(("-", "*", "|"))
        and not seg[0].isdigit()
    )


def _merge_small(text: str, spans: list[Span], chunk_size: int) -> list[Span]:
    """Greedily glue neighbouring pieces back together while they fit in chunk_size.

    Without this step, every short line would be its own tiny chunk.
    A heading STARTS a new chunk: it belongs with the section below it, not the paragraph
    above it. Exception: if the current chunk holds only headings so far (document title
    followed by the first section heading), keep stacking, or the title would be a lone chunk.
    """
    def only_headings(start: int, end: int) -> bool:
        lines = [ln for ln in text[start:end].split("\n") if ln.strip()]
        return all(looks_like_heading(ln, 0, len(ln)) for ln in lines)

    merged: list[Span] = []
    for s, e in spans:
        fits = bool(merged) and e - merged[-1][0] <= chunk_size
        if fits and (not looks_like_heading(text, s, e) or only_headings(*merged[-1])):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def recursive_spans(text: str, chunk_size: int = CHUNK_SIZE) -> list[Span]:
    """Split by the largest natural unit that fits: paragraph > line > sentence > word > char."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    pieces = _split_recursive(text, 0, len(text), SEPARATORS, chunk_size)
    spans = []
    for s, e in _merge_small(text, pieces, chunk_size):
        span = strip_span(text, s, e)
        if span:
            spans.append(span)
    return spans


# =============================================================================
# 3. Documents -> Chunks
# =============================================================================
def chunk_document(doc: Document, chunk_size: int = CHUNK_SIZE) -> list[Chunk]:
    """Split one Document into Chunks."""
    return [
        Chunk(
            chunk_id=f"{doc.doc_id}-{i:03d}",
            doc_id=doc.doc_id,
            chunk_index=i,
            text=doc.text[start:end],
            start_char=start,
            end_char=end,
            source=doc.source,
            title=doc.title,
            date=doc.date,
            metadata=dict(doc.metadata),     # copy, so chunks never share one dict
        )
        for i, (start, end) in enumerate(recursive_spans(doc.text, chunk_size))
    ]


def chunk_documents(docs: list[Document], chunk_size: int = CHUNK_SIZE) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc, chunk_size)]


# =============================================================================
# 4. Persistence (JSONL, same as Phase 1)
# =============================================================================
def save_chunks(chunks: list[Chunk], path: str | Path = CHUNKS_FILE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    return path


def load_chunks(path: str | Path = CHUNKS_FILE) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    documents = load_documents(DOCUMENTS_FILE)
    chunks = chunk_documents(documents)
    save_chunks(chunks)

    sizes = [len(c.text) for c in chunks]
    print(f"{len(documents)} documents -> {len(chunks)} chunks -> {CHUNKS_FILE}")
    print(f"chars per chunk: min {min(sizes)}, avg {sum(sizes) // len(sizes)}, max {max(sizes)}")
    for chunk in chunks[:3]:
        preview = chunk.text.replace("\n", " ⏎ ")
        print(f"\n[{chunk.chunk_id}] ({len(chunk.text)} chars) {preview[:110]} ...")
