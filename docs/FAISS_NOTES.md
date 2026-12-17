# FAISS notes: what we use and how to explain it

**Written:** 2026-12-17 · **Code:** `fraud_intel_app/rag/vector_store.py` (Phase 4)

## 1. What `IndexFlatIP` is

FAISS (Facebook AI Similarity Search, by Meta) is the library. `IndexFlatIP` is one of the index
types that come with it. You choose an index type when you create the index:

```python
import faiss
index = faiss.IndexFlatIP(512)     # 512 = vector size from Titan
index.add(vectors)                 # vector i <-> chunks[i]
scores, ids = index.search(query_vectors, 3)
```

**The name tells you what it does:**

| Part | Meaning |
|---|---|
| **Index** | a structure that holds vectors and searches them |
| **Flat** | no shortcuts: stores the vectors as they are and compares the question with **every** vector (exact, brute force) |
| **IP** | **Inner Product** (dot product) is the similarity score |

## 2. Other index types inside FAISS

| Index | How it searches | When to use |
|---|---|---|
| `IndexFlatIP` ← **ours** | exact, inner product | small or medium data; our vectors have length 1, so IP = cosine |
| `IndexFlatL2` | exact, L2 (straight-line) distance | when the vectors aren't normalised |
| `IndexHNSWFlat` | approximate, builds a graph of neighbours | millions of vectors, very fast |
| `IndexIVFFlat` | approximate, groups the vectors into clusters and searches only the closest clusters | millions of vectors; needs a training step first |

All of them share the same `index.add(...)` and `index.search(...)` methods, so moving to HNSW
later means changing just the one line that creates the index.

## 3. Interview: "Why did you use FAISS?"

**Short version (about 30 seconds):**

> "I needed fast similarity search over my chunk embeddings. FAISS is Meta's open-source library
> for that. It runs **inside the application**, so there's no server to run or pay for, which
> mattered because I was deploying on AWS on a tight budget. A managed option like OpenSearch
> charges by the hour even when idle. I used `IndexFlatIP`, which does exact search. Because my
> Titan embeddings are normalised to length 1, inner product equals cosine similarity. With 56
> chunks, exact search takes well under a millisecond. If the corpus grew to millions of vectors,
> I could switch to an approximate index like HNSW or IVF without rewriting the search code."

**Likely follow-up questions:**

| They ask | You say |
|---|---|
| *"Couldn't you just use NumPy?"* | "Yes. At this size the results would be identical, since it's the same dot product. I chose FAISS for built-in save/load and a clear path to scale. The trade-off is about 70 MB more in the container." **Being honest here scores points.** |
| *"Why `IndexFlatIP` and not HNSW?"* | "Flat is exact and needs no tuning. HNSW/IVF are approximate: faster on millions of vectors, but they can miss results and have parameters to tune. Not worth it for 56 chunks." |
| *"Why inner product and not L2 distance?"* | "My vectors have length 1, so inner product = cosine similarity, and the ranking matches L2 distance anyway." |
| *"Why not Pinecone or OpenSearch?"* | "They're hosted services: extra cost, network latency, another thing to run. They make sense for large data that changes often, or when you need filtering and multi-tenancy. Mine is small and changes rarely, so I rebuild the index offline and ship it with the app." |
| *"What does FAISS **not** store?"* | "Only vectors. I keep the chunk texts and sources in a JSONL file in the same order, and `load_index` checks the counts match so results never point to the wrong chunk." |
| *"How much does a search cost?"* | "FAISS itself is $0. One Titan call embeds the question, about $0.0000004, and it's free if cached." |

## 4. Cost comparison of vector stores

| Option | What it is | Cost |
|---|---|---|
| **NumPy** | arrays in your own code, saved as a file | **$0** |
| **FAISS** ← **ours** | a free open-source library that runs inside your app | **$0** in credits; an extra dependency (~70 MB) |
| **OpenSearch (AWS)** | a managed search service that runs on AWS servers | **Charged by the hour while it's running**, even when nobody searches |
| **Pinecone** | an outside company's hosted vector database | Not on the AWS bill; has its own free tier, but adds another account, API key and network call |

The embedding cost (Titan) is the same whichever store is used. The store only decides where the
vectors are kept and how they are searched. See [BEDROCK_COSTS.md](BEDROCK_COSTS.md).
