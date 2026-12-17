'''
This module handles Phase 1 (ingestion) of the RAG pipeline.
It reads the Markdown notes in data/knowledge_base/, removes the Markdown syntax, cleans the text,
and saves one document per file (text + metadata) to index_store/documents.jsonl.

Run: cd fraud_intel_app && uv run python -m rag.ingestion
'''

import hashlib
import json
import os
import re
import unicodedata
from datetime import datetime

# Set paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TRUNK_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..'))
KNOWLEDGE_BASE_DIR = os.path.join(TRUNK_DIR, 'data', 'knowledge_base')
INDEX_DIR = os.path.join(TRUNK_DIR, 'index_store')
DOCUMENTS_FILE = os.path.join(INDEX_DIR, 'documents.jsonl')

DATE_FORMATS = ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%B %d, %Y", "%d %B %Y"]


# 1. Stable id for a file: the same file name always gives the same id
def make_doc_id(source):
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


# 2. Read the front matter (the block between the first two '---' lines)
#    ---
#    title: Money Mule Accounts
#    date: 2026-12-16
#    ---
def parse_front_matter(raw):
    match = re.match(r"\A---\s*\n(.*?)\n---\s*\n", raw, flags=re.DOTALL)
    if not match:
        return {}, raw

    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, _, value = line.partition(":")      # split on the FIRST colon only
            meta[key.strip().lower()] = value.strip().strip("\"'")
    body = raw[match.end():]
    return meta, body


# 3. Turn a date like '15/01/2024' or 'January 15, 2024' into '2024-01-15' (None if unknown)
def parse_date(value):
    if not value:
        return None
    value = value.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", value):
        value = value[:10]                           # drop a time part like 'T09:30:00Z'

    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return None


# 4. Unicode clean-up: ligatures, invisible characters, curly quotes
#    (otherwise "customer’s" and "customer's" would be different strings)
def normalize_unicode(text):
    text = unicodedata.normalize("NFKC", text)
    for invisible in ["\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"]:
        text = text.replace(invisible, "")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    return text


# 5. Squeeze spaces, keep at most one blank line between paragraphs
#    (paragraph breaks are kept on purpose: chunking splits on them)
def collapse_whitespace(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# 6. Remove Markdown syntax but keep the words and the line structure
#    (order matters: images before links, because ![alt](url) also looks like [alt](url))
def markdown_to_text(md):
    text = re.sub(r"^```.*$", "", md, flags=re.MULTILINE)                  # code fences (keep code)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)                   # ![alt](url) -> alt
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)                    # [text](url) -> text
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)              # '## Heading' -> 'Heading'
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)                # '> quote' -> 'quote'
    text = re.sub(r"^\s*\|?\s*:?-{3,}.*$", "", text, flags=re.MULTILINE)    # table rules / '---'
    text = re.sub(r"^\|(.*)\|\s*$", r"\1", text, flags=re.MULTILINE)        # outer table pipes
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)                         # **bold** -> bold
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", text)  # *italic* -> italic
    text = re.sub(r"`([^`]*)`", r"\1", text)                                # `code` -> code
    return text


# 7. Read one .md file and return it as a document (a dict)
def load_markdown(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    meta, body = parse_front_matter(raw)
    file_name = os.path.basename(path)

    # title: front matter > first '# Heading' > file name
    first_heading = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
    if meta.get("title"):
        title = meta["title"]
    elif first_heading:
        title = first_heading.group(1).strip()
    else:
        title = os.path.splitext(file_name)[0]

    # any other front matter fields (category, ...) go into metadata
    metadata = {k: v for k, v in meta.items() if k not in ["title", "date", "source"]}
    if "source" in meta:
        metadata["origin"] = meta["source"]          # kept apart from the file name

    return {
        "doc_id": make_doc_id(file_name),
        "text": collapse_whitespace(normalize_unicode(markdown_to_text(body))),
        "source": file_name,
        "title": title,
        "date": parse_date(meta.get("date")),
        "metadata": metadata,
    }


# 8. Load every .md file of a folder (sorted, so the order is always the same)
#    One broken file should not stop the whole run, so it is skipped with a message.
def load_directory(directory=KNOWLEDGE_BASE_DIR):
    docs = []
    for file_name in sorted(os.listdir(directory)):
        if not file_name.endswith(".md"):
            continue
        try:
            docs.append(load_markdown(os.path.join(directory, file_name)))
        except Exception as e:  # noqa: BLE001 - any broken file is skipped on purpose
            print(f"Skipping {file_name}: {e}")
    return docs


# 9. Save / load documents as JSONL (one JSON object per line)
def save_documents(docs, path=DOCUMENTS_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return path


def load_documents(path=DOCUMENTS_FILE):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Run this file directly to build documents.jsonl
if __name__ == "__main__":
    documents = load_directory()
    save_documents(documents)

    for doc in documents:
        print(f"{doc['source']:38} {doc['date'] or '-':10} {len(doc['text']):>6} chars  {doc['title'][:45]}")
    total_chars = sum(len(doc["text"]) for doc in documents)
    print(f"\nTotal: {len(documents)} documents, {total_chars:,} characters -> {DOCUMENTS_FILE}")
