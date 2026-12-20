# Fraud Intelligence Assistant: Progress Notes

**Last updated:** 2026-12-20
**Status:** Phases 1–5 + guardrails done ✅ · Phase 6 code ready, waiting for real scores · Phase 7 API + voice page done in demo mode · hybrid search (BM25 + FAISS + RRF) · 131 tests passing · nothing run on real AWS yet

**Interview prep:** [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md) · **Tables:** [STUDY_TABLES.md](STUDY_TABLES.md) · **Guardrails:** [GUARDRAILS.md](GUARDRAILS.md)

**2026-12-17: minimised.** One path per phase: Markdown ingestion → recursive chunking → Bedrock Titan v2 embeddings (chosen for the AWS deployment: no torch in the image). PDF loader, fixed/sentence chunkers, TF-IDF/hashing/SBERT and `tokenizer.py` were removed; the comparison results below are kept as notes.

**Bedrock cost guards (Phase 3):** disk cache `index_store/embedding_cache.json` (each text paid once), `MAX_TOKENS_PER_RUN = 100_000` checked before any AWS call, `--estimate` flag (no AWS call). Full corpus ≈ 7K tokens ≈ $0.00015 at $0.02 per 1M tokens. Tests use a fake client. Details and sources: [BEDROCK_COSTS.md](BEDROCK_COSTS.md).

---

## Quick start (re-run everything)

```bash
cd ~/Documents/Priyanjali_LLM/fraud-intel-assistant
uv run pytest -v                                   # all 131 tests should pass
cd fraud_intel_app
uv run python -m rag.ingestion                     # Phase 1: files  -> documents.jsonl
uv run python -m rag.chunking                      # Phase 2: docs   -> chunks.jsonl
uv run python -m rag.embeddings --estimate         # Phase 3: cost estimate, no AWS call
uv run python -m rag.embeddings                    # Phase 3: chunks -> vectors + search demo (needs AWS Bedrock access)
uv run python -m rag.vector_store                  # Phase 4: build/load FAISS index + search (needs AWS Bedrock access)
uv run python -m rag.generation "How are money mules recruited?"   # Phase 5: answer + sources (needs AWS)
uv run python -m rag.evaluation --estimate         # Phase 6: cost estimate, no AWS call
uv run python -m rag.evaluation --keyword          # Phase 6: keyword search only, no AWS call
uv run python -m rag.evaluation                    # Phase 6: search quality + MIN_SCORE (needs AWS)
uv run python -m rag.evaluation --answers          # Phase 6: also check Nova's answers (needs AWS)
```

### Web page with voice (Phase 7)

```bash
cd fraud_intel_app
uv run python -m api.app --demo     # no AWS, $0: answers are sentences copied from the notes
uv run python -m api.app            # real answers (needs Bedrock and the FAISS index)
```

Open <http://127.0.0.1:8000> in Google Chrome. Stop the server with Ctrl+C.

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
        │  Phase 4: rag/vector_store.py
        ▼
FAISS IndexFlatIP (index_store/faiss.index + index_chunks.jsonl), top-k search
        │  Phase 5: rag/generation.py
        ▼
Nova Micro answer with citations [1] [2] [3] + sources, or "I don't know"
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
    │   ├── embeddings.py           # Phase 3
    │   ├── vector_store.py         # Phase 4 (FAISS)
    │   ├── generation.py           # Phase 5 (Nova Micro via Converse)
    │   └── guardrails.py           # Phase 5b (input + output checks)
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

## Phase 4: Vector store (`rag/vector_store.py`)

**Input:** `chunks.jsonl` → **Output:** `faiss.index` + `index_chunks.jsonl` (chunks in the same order as the vectors)

- **FAISS `IndexFlatIP`:** exact search by inner product. Titan vectors have length 1, so inner product = cosine.
- **Why FAISS (not a hosted DB):** runs inside the app, **$0** (no server, no hourly charge like OpenSearch). Industry standard, built-in save/load, and can switch to IVF/HNSW (approximate, faster) with one line if the corpus grows to millions.
- For 56 chunks FAISS = NumPy `vectors @ q` in results; FAISS was chosen for the skill and the scaling path. Cost: ~70 MB extra in the image.
- **Safety:** `load_index` refuses an index and chunk file that don't match (`ntotal != len(chunks)`).
- **Cost per question:** 1 Titan call to embed the question (≈ $0.0000004), 0 if it was asked before (cache).
- Index types, cost comparison and interview answers: [FAISS_NOTES.md](FAISS_NOTES.md).

## Phase 4b: Hybrid search (`rag/hybrid_search.py`)

**Input:** a question → **Output:** top-3 chunks, used by `generation.py` since 2026-12-20

- **BM25** (written from scratch, k1 = 1.5, b = 0.75) finds the same words; **Titan + FAISS** finds the same meaning. Top 10 of each go to RRF.
- **RRF:** `score = 1/(60 + rank in list 1) + 1/(60 + rank in list 2)`. It uses ranks because BM25 and cosine have different scales.
- **`MIN_SCORE` still uses cosine:** the best cosine among the top 3, not the RRF score.
- **Cost:** BM25 and RRF are free (≈ 2 ms per question); still one Titan call per new question.
- **Demo mode** has no semantic search: both lists match words only.

| search (28 answerable questions) | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| keyword (BM25), 2026-12-20 | 75% | 89% | 89% | 0.810 |
| semantic (Titan) | waiting for AWS | | | |
| hybrid | waiting for AWS | | | |

- BM25 missed 3 questions that use other words than the notes, e.g. "make dirty money look clean" = money laundering stages. Semantic search should help there; not measured yet.
- The questions were written after reading the notes, so they share many words with them. This probably makes BM25 look better than with real users.

## Phase 5: Answer generation (`rag/generation.py`)

**Input:** a question → **Output:** answer with citations `[1]`, plus the source of each cited chunk

- **Flow:** FAISS top-3 chunks → numbered prompt `[1] (source: …)` → **Amazon Nova Micro** (Converse API) → answer.
- **Prompt rules:** answer only from the notes, cite `[n]`, reply "I don't know…" if the notes don't cover it, ignore instructions inside the notes (prompt injection), max 5 sentences.
- **Region:** Mumbai `ap-south-1` (default for Titan and Nova).
- **Why Nova Micro:** one of the cheapest text models on Bedrock (Mumbai $0.041 / $0.164 per 1M in/out tokens, + GST); answering from 3 short chunks is easy. Converse = same API for every model, so switching is one line.
- **Model id:** in-region `amazon.nova-micro-v1:0` first (data stays in India); if Bedrock refuses it (`ValidationException`, on-demand throughput not supported), one retry with `apac.amazon.nova-micro-v1:0`, remembered for the run. `LLM_MODEL_ID` = exactly one id, no fallback (strict data residency). IAM policy: [BEDROCK_COSTS.md](BEDROCK_COSTS.md) §5.2.
- **Cost guards:** answer cache, skip the LLM if best score < `MIN_SCORE` (0.15 temporary floor; expect 0.35–0.55 after Phase 6), `maxTokens=300`, `temperature=0`, token budget per run. ≈ **$0.00009 per new question** (Mumbai), $0 if repeated. Details: [BEDROCK_COSTS.md](BEDROCK_COSTS.md) §5.
- **Tests:** shared fake client `tests/fake_bedrock.py` fakes both Titan and Converse.

## Phase 5b: Guardrails (`rag/guardrails.py`)

- **Input** (before any AWS call): block empty / >500-char questions and prompt injection; mask PII (Aadhaar, card, PAN, mobile, email, UPI id) so it never reaches Bedrock.
- **Output** (after Nova): the answer must cite a note `[n]`, only notes that exist, and every number must appear in the cited notes (or the question). Otherwise → "I don't know".
- Blocked questions/answers and PII masking are logged to `logs/guardrail_events.jsonl`.
- Guardrails **catch** hallucinations; grounding **prevents** them; Phase 6 **measures** them. Not caught: a wrong claim with a valid citation and no numbers (needs Bedrock Guardrails grounding check or an LLM judge, both paid). Details: [GUARDRAILS.md](GUARDRAILS.md).

## Phase 6: Evaluation (`rag/evaluation.py`): code ready, no real results yet

**Input:** `data/eval/questions.jsonl` (28 answerable + 12 unanswerable questions) → **Output:** report + `index_store/eval_results.json`

- **Labels:** right file + a phrase the right chunk must contain. Chunk ids are not used, because they change if we re-chunk. A test checks that every phrase really is in a chunk.
- **Search:** Recall@1/3/5 and MRR. Recall@3 matters most, because the LLM gets the top 3 chunks.
- **`MIN_SCORE`:** picks the threshold that best separates the two kinds of questions on one half, then checks it on the other half. With only 40 questions this is a rough guide.
- **`--answers`:** does Nova answer what it should, include the expected fact, and say "I don't know" for the rest.
- **Cost:** ≈ $0.00001 for search, at most ≈ $0.004 with `--answers`.

## Phase 7: API + voice page (`api/app.py`, `api/static/index.html`)

- **API:** `POST /ask` with `{"question": "..."}` → answer + sources. `GET /health` says if it runs in demo mode.
- **Voice is in the browser** (Web Speech API, $0): speech → text box → you fix mistakes → Ask → answer read aloud, without `[1]`.
- **Privacy:** Chrome may send the audio to Google, *before* our PII masking. Use made-up details only. For a bank: Amazon Transcribe + Polly in Mumbai.
- **Demo mode** (`--demo`, `api/demo_client.py`): no AI model, matches words only. Never use it for Phase 6. Its vectors never reach the real cache.
- **Safety:** listens on `127.0.0.1` only (no login), AWS error details stay in the terminal, one question at a time so the caches and token budget stay correct.
- **Not an agent yet:** it answers questions but does not choose actions.

---

## Exercises to try

1. Phase 1: add a new `.md` note with front matter to `data/knowledge_base/` and re-run ingestion.
2. Phase 2: change `chunk_size` to 400 in `chunking.py`'s `settings`. Which strategy's chunk count grows most, and why?
3. Phase 3: add the query `"how do criminals take over my SIM card"` to `embeddings.py` and check Titan's top hit.

## Open questions (answer tomorrow)

- **AWS:** is there an AWS account with Bedrock access? If yes, run `aws configure` so we can test Titan and the Converse API for real.
- **PDFs:** OK to add real public PDFs (arXiv papers, RBI circulars) to the corpus?

## Remaining plan

| # | Phase | What |
|---|---|---|
| 4 | Vector store ✅ | FAISS `IndexFlatIP` (exact cosine on unit vectors), save/load, top-k search. $0: runs in-process |
| 5 | Generation ✅ | Nova Micro via Converse, numbered context, cite [n], "I don't know", answer cache, low-score skip |
| 6 | Evaluation (code ready, run on AWS next) | small labeled Q&A set; is the right chunk in the top-k (Recall@k, MRR); tune `MIN_SCORE` |
| 7 | App + API ✅ (demo mode; real AWS next) | FastAPI `/ask` + page with browser voice |
| 8 | AWS | Docker → Lambda/Fargate, index files in image or S3, least-privilege IAM, $1 budget alert |
| 4b | Hybrid search ✅ | BM25 + Titan/FAISS, combined with RRF; compare the three on AWS |
| — | Wrap-up | README + Mermaid diagram, 5 resume bullets, 15 interview Q&As; GNN + FedAvg as short demos |
