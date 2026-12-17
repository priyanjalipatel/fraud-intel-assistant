'''
Phase 1 - Ingestion (Markdown only).

Input : .md files in data/knowledge_base/
Output: index_store/documents.jsonl, one clean `Document` per file (text + metadata)

    note.md ──► parse front matter ──► strip Markdown ──► clean ──► Document ──► documents.jsonl

Run:  cd fraud_intel_app && uv run python -m rag.ingestion
'''

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# ----- Paths: resolve everything from this file -----
CURRENT_DIR = Path(__file__).resolve().parent             # .../fraud_intel_app/rag
TRUNK_DIR = CURRENT_DIR.parent                            # .../fraud_intel_app
KNOWLEDGE_BASE_DIR = TRUNK_DIR / "data" / "knowledge_base"
INDEX_DIR = TRUNK_DIR / "index_store"
DOCUMENTS_FILE = INDEX_DIR / "documents.jsonl"


# =============================================================================
# 1. The data model
# =============================================================================
@dataclass
class Document:
    """One Markdown file as clean text plus metadata."""

    doc_id: str                 # stable id derived from the file name
    text: str                   # cleaned plain text
    source: str                 # file name, used for citations
    title: str
    date: str | None = None     # ISO "YYYY-MM-DD" if we could find one
    metadata: dict[str, str] = field(default_factory=dict)  # category, origin, ...


def make_doc_id(source: str) -> str:
    """Deterministic id: re-ingesting the same file always gives the same id."""
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


# =============================================================================
# 2. Metadata helpers
# =============================================================================
def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split a Markdown file into (front-matter dict, body).

    Front matter is the block between the first two '---' lines:
        ---
        title: Money Mule Accounts
        date: 2026-12-16
        ---
    It only holds flat 'key: value' pairs, so we parse it by hand. No YAML library needed.
    """
    match = re.match(r"\A---\s*\n(.*?)\n---\s*\n", raw, flags=re.DOTALL)
    if not match:
        return {}, raw

    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, _, value = line.partition(":")      # split on the FIRST colon only
            meta[key.strip().lower()] = value.strip().strip("\"'")
    return meta, raw[match.end():]


_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%B %d, %Y", "%d %B %Y")


def parse_date(value: str | None) -> str | None:
    """Turn common date spellings into ISO 'YYYY-MM-DD'; return None if nothing matches."""
    if not value:
        return None
    value = value.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", value):
        value = value[:10]                           # drop a time part like 'T09:30:00Z'

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return None


# =============================================================================
# 3. Cleaning
# =============================================================================
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def normalize_unicode(text: str) -> str:
    """NFKC-normalise, drop invisible characters, straighten curly quotes.

    Without this, "customer\u2019s" and "customer's" would be different strings.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ZERO_WIDTH)
    return text.translate(_QUOTES)


def collapse_whitespace(text: str) -> str:
    """Squeeze spaces/tabs, keep at most one blank line between paragraphs.

    Paragraph breaks ('\\n\\n') are kept on purpose: Phase 2 chunking splits on them.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def markdown_to_text(md: str) -> str:
    """Strip Markdown syntax but keep the words and the line/paragraph structure.

    Each regex removes one kind of syntax; the order matters (images before links,
    because an image ![alt](url) also looks like a link [alt](url)).
    """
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


# =============================================================================
# 4. Loading
# =============================================================================
def load_markdown(path: str | Path) -> Document:
    """Read one .md file -> Document."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)

    # title: front matter > first '# Heading' > file name
    first_heading = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
    title = meta.get("title") or (first_heading.group(1).strip() if first_heading else path.stem)

    extra = {k: v for k, v in meta.items() if k not in {"title", "date", "source"}}
    if "source" in meta:
        extra["origin"] = meta["source"]   # e.g. "Study notes ...", kept apart from the file name

    return Document(
        doc_id=make_doc_id(path.name),
        text=collapse_whitespace(normalize_unicode(markdown_to_text(body))),
        source=path.name,
        title=title,
        date=parse_date(meta.get("date")),
        metadata=extra,
    )


def load_directory(directory: str | Path = KNOWLEDGE_BASE_DIR) -> list[Document]:
    """Load every .md file in `directory`, in sorted (reproducible) order.

    One broken file must not stop the whole run, so errors are logged and skipped.
    """
    docs: list[Document] = []
    for path in sorted(Path(directory).glob("*.md")):
        try:
            docs.append(load_markdown(path))
        except Exception as exc:  # noqa: BLE001 - deliberately broad, see docstring
            logger.error("Failed to load %s: %s", path.name, exc)
    return docs


# =============================================================================
# 5. Persistence: JSONL (one JSON object per line)
# =============================================================================
def save_documents(docs: list[Document], path: str | Path = DOCUMENTS_FILE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")
    return path


def load_documents(path: str | Path = DOCUMENTS_FILE) -> list[Document]:
    with Path(path).open(encoding="utf-8") as f:
        return [Document(**json.loads(line)) for line in f if line.strip()]


def ingest(directory: str | Path = KNOWLEDGE_BASE_DIR,
           output: str | Path = DOCUMENTS_FILE) -> list[Document]:
    """End-to-end Phase 1: load + clean + save."""
    docs = load_directory(directory)
    save_documents(docs, output)
    logger.info("Ingested %d documents -> %s", len(docs), output)
    return docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    documents = ingest()
    for d in documents:
        print(f"{d.source:38} {d.date or '-':10} {len(d.text):>6} chars  {d.title[:45]}")
    print(f"\nTotal: {len(documents)} documents, {sum(len(d.text) for d in documents):,} characters")
