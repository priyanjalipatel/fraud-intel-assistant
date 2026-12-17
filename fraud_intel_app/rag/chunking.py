'''
This module handles Phase 2 (chunking) of the RAG pipeline.
It splits every document from documents.jsonl into small chunks (max 800 characters)
and saves them to index_store/chunks.jsonl.

Splitting is recursive: first on paragraphs, then lines, then sentences, then words,
and small pieces are glued back together. So sections and paragraphs stay whole.
(Fixed-size and sentence chunkers were compared on Day 1: recursive cut the fewest sentences.)

Each chunk keeps its (start_char, end_char) position, so chunk text == doc text[start:end].

Run: cd fraud_intel_app && uv run python -m rag.chunking
'''

import json
import os

from rag.ingestion import DOCUMENTS_FILE, INDEX_DIR, load_documents

# Set paths and settings
CHUNKS_FILE = os.path.join(INDEX_DIR, 'chunks.jsonl')
CHUNK_SIZE = 800                                  # max characters per chunk (about 200 tokens)
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]        # paragraph, line, sentence, word, character


# 1. Move start/end past spaces and newlines (None if nothing is left)
def strip_span(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        return (start, end)
    return None


# 2. Cut text[start:end] into pieces of at most chunk_size, using the biggest separator that works
def split_recursive(text, start, end, separators, chunk_size):
    if end - start <= chunk_size:
        return [(start, end)]

    # nothing left to split on: hard cut every chunk_size characters
    if not separators or separators[0] == "":
        return [(s, min(s + chunk_size, end)) for s in range(start, end, chunk_size)]

    sep = separators[0]
    finer_separators = separators[1:]

    # cut after every separator (the separator stays with the left piece)
    pieces = []
    pos = start
    idx = text.find(sep, pos, end)
    while idx != -1:
        pieces.append((pos, idx + len(sep)))
        pos = idx + len(sep)
        idx = text.find(sep, pos, end)
    pieces.append((pos, end))

    # separator not found: try the next, finer one
    if len(pieces) == 1:
        return split_recursive(text, start, end, finer_separators, chunk_size)

    # pieces that are still too big are split again with a finer separator
    result = []
    for s, e in pieces:
        if e - s > chunk_size:
            result.extend(split_recursive(text, s, e, finer_separators, chunk_size))
        else:
            result.append((s, e))
    return result


# 3. Guess if a line is a heading: short, one line, no closing punctuation, not a list item
#    (the '#' markers were removed in Phase 1, so we look at the shape of the line)
#    "How mules are recruited" -> True,  "- Fake job offers" / "A full sentence." -> False
def looks_like_heading(text, start, end):
    line = text[start:end].strip()
    return (
        0 < len(line) <= 80
        and "\n" not in line
        and line[-1] not in ".!?:;,)\"'"
        and not line.startswith(("-", "*", "|"))
        and not line[0].isdigit()
    )


def only_headings(text, start, end):
    lines = [line for line in text[start:end].split("\n") if line.strip()]
    return all(looks_like_heading(line, 0, len(line)) for line in lines)


# 4. Glue small neighbouring pieces together while they still fit in chunk_size
#    - a heading STARTS a new chunk (it belongs to the section below it)
#    - except when the chunk so far is only headings (title + first heading), so the
#      document title does not end up as a tiny chunk on its own
def merge_small(text, spans, chunk_size):
    merged = []
    for s, e in spans:
        if merged:
            last_start, last_end = merged[-1]
            fits = e - last_start <= chunk_size
            is_heading = looks_like_heading(text, s, e)
            if fits and (not is_heading or only_headings(text, last_start, last_end)):
                merged[-1] = (last_start, e)
                continue
        merged.append((s, e))
    return merged


# 5. Full recursive chunker: split, merge, trim spaces
def recursive_spans(text, chunk_size=CHUNK_SIZE):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    pieces = split_recursive(text, 0, len(text), SEPARATORS, chunk_size)
    spans = []
    for s, e in merge_small(text, pieces, chunk_size):
        span = strip_span(text, s, e)
        if span:
            spans.append(span)
    return spans


# 6. Turn one document into a list of chunks (each chunk copies the document's metadata)
def chunk_document(doc, chunk_size=CHUNK_SIZE):
    chunks = []
    for i, (start, end) in enumerate(recursive_spans(doc["text"], chunk_size)):
        chunks.append({
            "chunk_id": f"{doc['doc_id']}-{i:03d}",          # e.g. "33db0846c2ee-002"
            "doc_id": doc["doc_id"],
            "chunk_index": i,
            "text": doc["text"][start:end],
            "start_char": start,
            "end_char": end,
            "source": doc["source"],
            "title": doc["title"],
            "date": doc["date"],
            "metadata": dict(doc["metadata"]),               # a copy, so chunks never share one dict
        })
    return chunks


def chunk_documents(docs, chunk_size=CHUNK_SIZE):
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size))
    return all_chunks


# 7. Save / load chunks as JSONL
def save_chunks(chunks, path=CHUNKS_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return path


def load_chunks(path=CHUNKS_FILE):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Run this file directly to build chunks.jsonl
if __name__ == "__main__":
    documents = load_documents(DOCUMENTS_FILE)
    chunks = chunk_documents(documents)
    save_chunks(chunks)

    sizes = [len(chunk["text"]) for chunk in chunks]
    print(f"{len(documents)} documents -> {len(chunks)} chunks -> {CHUNKS_FILE}")
    print(f"chars per chunk: min {min(sizes)}, avg {sum(sizes) // len(sizes)}, max {max(sizes)}")
    for chunk in chunks[:3]:
        preview = chunk["text"].replace("\n", " ⏎ ")
        print(f"\n[{chunk['chunk_id']}] ({len(chunk['text'])} chars) {preview[:110]} ...")
