# Study tables (2026-12-20)

All the tables from today's session in one place, for quick revision.
More detail: [PROGRESS.md](PROGRESS.md), [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md).

## 1. Steps after the vector store

| Step | File | What it does |
|---|---|---|
| **4b. Hybrid search** | `rag/hybrid_search.py` | BM25 + FAISS, combined with RRF → top 3 chunks |
| **5. Generation** | `rag/generation.py` | Top 3 chunks → numbered prompt → Nova Micro → answer with `[1]` citations, or "I don't know" |
| **5b. Guardrails** | `rag/guardrails.py` | Before: mask PII, block prompt injection. After: check citations and numbers |
| **6. Evaluation** | `rag/evaluation.py` | Recall@k, MRR, choosing `MIN_SCORE`. Only BM25 is measured so far |
| **7. API** | `api/app.py` | FastAPI `/ask`: send a question, get the answer and sources |
| **7b. Voice** | `api/static/index.html` | Browser turns speech into text, then reads the answer aloud |
| **8. Deployment** | not started | Docker → AWS, index files, small IAM permissions |

## 2. Keyword or semantic? It depends on the vectors

Cosine similarity only measures how close two vectors are.

| Vectors made by | Compared with | Type of search |
|---|---|---|
| Word counting (our demo) | cosine | **keyword** |
| Titan | cosine | **semantic** (meaning) |

Hybrid = BM25 (keyword) + Titan/FAISS (semantic), combined with RRF.

Before and after adding BM25:

| | Before | Now |
|---|---|---|
| **Real mode** | Titan + cosine = semantic | Titan + cosine **and** BM25, combined with RRF = hybrid |
| **Demo mode** | word counting + cosine = keyword | word counting + cosine **and** BM25 = still only keyword |

It is semantic because of **Titan**, not because of cosine. The semantic search has not run yet
(Bedrock is blocked).

## 3. RRF example: score = sum of 1 / (60 + rank)

| Chunk | BM25 rank | Titan rank | RRF score |
|---|---|---|---|
| found by both | 1 | 2 | 1/61 + 1/62 = **0.0325** |
| found by one | 1 | not in the list | 1/61 = 0.0164 |

## 4. Search results (28 answerable questions)

| Search | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| Keyword (BM25) | 75% | 89% | 89% | 0.810 |
| Semantic (Titan) | needs AWS | | | |
| Hybrid | needs AWS | | | |

Probably a bit high for BM25: the questions were written after reading the notes, so they share words.

The 3 questions BM25 missed (right chunk not in the top 3), because the words are different:

| Question says | Notes say |
|---|---|
| "money comes in and almost all of it leaves" | "large credits are followed by near-equal debits" |
| "once it confirms an account is a mule" | "when a mule account is identified... debit freeze" |
| "make dirty money look clean" | "placement, layering, integration" |

Titan compares meaning, so it may find these. Not measured yet.

## 5. `MIN_SCORE` as a yes/no classifier

| | Score above `MIN_SCORE` | Score below `MIN_SCORE` |
|---|---|---|
| **Notes have the answer** | correct (TP) | wrongly refused (FN) |
| **Notes don't have it** | wrongly let through (FP) | correctly stopped (TN) |

| Metric | Formula | Meaning here |
|---|---|---|
| Recall | TP / (TP + FN) | answerable questions we kept |
| Specificity | TN / (TN + FP) | unanswerable questions we stopped |
| Balanced accuracy | (recall + specificity) / 2 | what our code uses |
| Precision | TP / (TP + FP) | of the questions let through, how many had an answer |
| F1 | 2 · precision · recall / (precision + recall) | ignores TN, so we don't use it |

## 6. Demo mode and real mode

| Step | Demo mode (`--demo`) | Real mode (needs Bedrock) |
|---|---|---|
| Input guardrails | real | real |
| Question → vector | word counting | Titan, which understands meaning |
| Keyword search (BM25) | real | real |
| Vector search | real FAISS, cosine | real FAISS, cosine |
| Combining (RRF) | real, but both lists match words only | real: words + meaning |
| `MIN_SCORE` check | real | real, with a better value after evaluation |
| Writing the answer | copies one sentence from the top 3 chunks | Nova Micro writes an answer with citations |
| Output guardrails | real | real |
| Voice | browser speech | browser speech |

## 7. Voice options

Compared from general knowledge; check prices and regions before using the AWS options.

| Option | Cost | Good | Not so good |
|---|---|---|---|
| **Browser speech** (chosen) | $0 | Simple, no AWS needed | Works best in Chrome, which may send audio to Google |
| **Amazon Transcribe + Polly** (later) | small, pay per use | All on AWS | More code, new IAM permissions |
| **Amazon Nova Sonic** | higher | Most natural conversation | Most complex, needs Bedrock, probably not in Mumbai |

## 8. AWS setup

`aws configure` answers (never write the real keys in this file):

| Question | Answer |
|---|---|
| Access Key ID | from the IAM user's access key page |
| Secret Access Key | from the same page, shown only once |
| Default region | `ap-south-1` |
| Output format | `json` |

Support case for `ValidationException: Operation not allowed`:

| Field | Choose |
|---|---|
| Case type | Account and billing (free) |
| Service | Account |
| Category | account restriction / verification, or the closest one |
| Severity | General question |
| Subject | `Bedrock "Operation not allowed" on new account` |
| Contact method | Web |
