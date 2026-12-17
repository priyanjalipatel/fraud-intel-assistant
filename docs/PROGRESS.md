# Fraud Intelligence Assistant: Progress Notes

**Last updated:** 2026-12-16 (Day 1 of 2)
**Status:** Phases 1–3 done ✅ · 42 tests passing · next: Phase 4 (vector store)

**2026-12-17: minimised.** One path per phase: Markdown ingestion → recursive chunking → Bedrock Titan v2 embeddings (chosen for the AWS deployment: no torch in the image). PDF loader, fixed/sentence chunkers, TF-IDF/hashing/SBERT and `tokenizer.py` were removed; the comparison results below are kept as notes.

**Bedrock cost guards (Phase 3):** disk cache `index_store/embedding_cache.json` (each text paid once), `MAX_TOKENS_PER_RUN = 100_000` checked before any AWS call, `--estimate` flag (no AWS call). Full corpus ≈ 7K tokens ≈ $0.00015 at $0.02 per 1M tokens. Tests use a fake client. Details and sources: [BEDROCK_COSTS.md](BEDROCK_COSTS.md).

---

## Quick start (re-run everything)

```bash
cd ~/Documents/Priyanjali_LLM/fraud-intel-assistant
uv run pytest -v                                   # all 42 tests should pass
cd fraud_intel_app
uv run python -m rag.ingestion                     # Phase 1: files  -> documents.jsonl
uv run python -m rag.chunking                      # Phase 2: docs   -> chunks.jsonl
uv run python -m rag.embeddings --estimate         # Phase 3: cost estimate, no AWS call
uv run python -m rag.embeddings                    # Phase 3: chunks -> vectors + search demo (needs AWS Bedrock access)
```

## Pipeline so far

```
data/knowledge_base/*.md
        │  Phase 1: rag/ingestion.py
        ▼
index_store/documents.jsonl        (8 clean documents + metadata)
        │  Phase 2: rag/chunking.py
        ▼
index_store/chunks.jsonl (56 chunks, max 800 chars)
        │  Phase 3: rag/embeddings.py
        ▼
vectors (56 × 512 with Titan v2), unit length, so cosine = dot product
        │  Phase 4 (next): rag/vector_store.py
        ▼
top-k search, saved to disk
```

## Project layout (BankEase style)

```
fraud-intel-assistant/
├── pyproject.toml                  # deps (uv: boto3 + numpy), pytest + ruff config
├── docs/PROGRESS.md                # ← this file
└── fraud_intel_app/
    ├── data/knowledge_base/        # 8 Markdown study notes (corpus)
    ├── rag/
    │   ├── ingestion.py            # Phase 1
    │   ├── chunking.py             # Phase 2
    │   └── embeddings.py           # Phase 3
    ├── index_store/                # generated JSONL outputs
    └── tests/                      # test_ingestion.py, test_chunking.py, test_embeddings.py
```

---

## Phase 1: Ingestion (`rag/ingestion.py`)

**Input:** `.md` and `.pdf` files → **Output:** `index_store/documents.jsonl`

- One `Document` dataclass for every format: `doc_id, text, source, title, doc_type, page, date, metadata`.
- **Markdown:** 1 Document per file. Metadata comes from the `---` front matter; syntax (`#`, `**`, `[link](url)`) is stripped.
- **PDF:** 1 Document **per page** (needed to cite "p. 4"). Cleaning fixes `detec-\ntion`, joins wrapped lines, and removes repeated headers/footers. Metadata comes from `/Title` and `/CreationDate`.
- `LOADERS = {".md": ..., ".pdf": ...}` is a dispatch table, so a new format is one line.
- **Why JSONL:** each line is one dictionary. It's streamable, appendable, human-readable, and the standard format for LLM datasets.
- **Bug found by tests:** masking digits made body lines like "Table 1/2/3" look like footers. Fix: only the top and bottom lines of a page can be removed.

## Phase 2: Chunking (`rag/chunking.py`)

**Input:** `documents.jsonl` → **Output:** `chunks.jsonl` (recursive only since 2026-12-17)

- **Why chunk:** embedding models have input limits (MiniLM: 256 tokens), one vector per whole document is too blurry, and LLM context costs money.
- **Chunk size:** max **800 characters (≈200 tokens)** for all strategies, so the comparison is fair.
- Chunkers return **spans** `(start, end)`, so `chunk.text == doc.text[start:end]` always holds.

| strategy | how it works | chunks | starts mid-word | ends mid-sentence |
|---|---|---|---|---|
| fixed | every 650 chars (800 − 150 overlap) | 41 | 53.7% ❌ | 78.0% |
| sentence | pack whole sentences, 1-sentence overlap | 43 | 0% | 27.9% |
| recursive | split on `\n\n` → `\n` → `. ` → ` `, then merge | 56 | 0% | **7.1%** ✅ |

- Fixed-size math: `step = size − overlap`, `#chunks ≈ ⌈(L − overlap)/step⌉`.
- **Bugs found by looking at output:** (1) `"2."` from a numbered list was split off as a sentence; (2) a heading got glued to the end of the previous chunk; (3) the doc title became a lone chunk. All fixed, with regression tests.
- **Still open:** retrieval quality per strategy is not measured yet (needs BM25 + eval in Phases 5/8). The heading detector misses numbered headings like `5. SIM-swap fraud`.

## Phase 3: Embeddings (`rag/embeddings.py`)

**Input:** chunk texts (with the doc title prepended as a "contextual header") → **Output:** `(n_chunks, dim)` float32 matrix, unit-length rows

- Cosine: `cos(q,d) = q·d / (‖q‖‖d‖)`. After L2-normalising, it's a dot product, so searching = `matrix @ query`.
- **TF-IDF from scratch:** `tf = 1 + ln(count)`, `idf = ln((1+N)/(1+df)) + 1`. Verified **identical to scikit-learn**.
- **Hashing from scratch:** `column = blake2b(word) mod 16384`, with no vocabulary. Uses `hashlib`, never Python's `hash()` (salted per process).
- **SBERT (all-MiniLM-L6-v2, 384-dim):** tokens → 6 transformer layers (self-attention `softmax(QKᵀ/√d)V`) → **mean pooling** → normalise. Our hand-written `mean_pool()` matches the library.
- **Bedrock Titan v2:** code written; tests use a fake client. **Not yet called on real AWS.**

| query | TF-IDF | SBERT |
|---|---|---|
| "deadline for filing a suspicious transaction report" | ❌ #2 (0.24) | ✅ #1 (0.52) |
| "people who rent out their bank account to criminals" | ✅ (0.18) | ✅ (0.55) |
| build time, 56 chunks | 0.01 s | 6.5 s |

Lesson: "deadline" isn't in the corpus, so TF-IDF can't match it, while SBERT understands it. TF-IDF is ~650× faster and explainable, so Phase 6 combines both.

---

## Exercises to try

1. Phase 1: add a new `.md` note with front matter to `data/knowledge_base/` and re-run ingestion.
2. Phase 2: change `chunk_size` to 400 in `chunking.py`'s `settings`. Which strategy's chunk count grows most, and why?
3. Phase 3: add the query `"how do criminals take over my SIM card"` to `embeddings.py` and check Titan's top hit.

## Open questions (answer tomorrow)

- **AWS:** is there an AWS account with Bedrock access? If yes, run `aws configure` so we can test Titan and the Converse API for real.
- **PDFs:** OK to add real public PDFs (arXiv papers, RBI circulars) to the corpus?

## Remaining plan (Day 2)

| # | Phase | What |
|---|---|---|
| 4 | Vector store | NumPy flat index, top-k cosine, save/load; why HNSW/IVF; compare with FAISS |
| 5 | BM25 | by hand (k1, b, idf); compare chunking strategies by Recall@k |
| 6 | Hybrid | Reciprocal Rank Fusion `1/(60 + rank)`; optional cross-encoder re-rank |
| 7 | Generation | numbered-context prompt, cite [n], "I don't know"; Bedrock Converse or a local LLM |
| 8 | Evaluation | labeled Q&A set; Recall@k, MRR, faithfulness; BM25 vs dense vs hybrid table |
| 9 | App + API | Streamlit (BankEase style: personas, flag-for-review) + FastAPI `/health /ingest /ask` |
| 10 | AWS | Docker → ECR → Lambda/Fargate, S3, least-privilege IAM, Terraform, GitHub Actions, cost |
| — | Wrap-up | README + Mermaid diagram, 5 resume bullets, 15 interview Q&As; GNN + FedAvg as short demos |
