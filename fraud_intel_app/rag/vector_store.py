'''
This module handles Phase 4 (vector store) of the RAG pipeline.
It puts the chunk vectors into a FAISS index, saves it to disk, and finds the chunks
that are closest in meaning to a question.

    build once:  chunks ──► Titan (cached) ──► FAISS index ──► index_store/faiss.index
                                                                + index_store/index_chunks.jsonl
    every question:  question ──► Titan (1 call) ──► FAISS search ──► top-k chunks + sources

Index type: IndexFlatIP = exact search by inner product (dot product).
Our Titan vectors all have length 1, so inner product = cosine similarity.
Exact search is right for a small corpus (56 chunks). For millions of vectors FAISS also has
approximate indexes (IVF, HNSW) that are faster but can miss a few results.

FAISS runs inside the app (no server), so it costs $0. Only the Titan calls cost money (cached).

Run: cd fraud_intel_app && uv run python -m rag.vector_store             (load or build, then search)
     cd fraud_intel_app && uv run python -m rag.vector_store --rebuild   (build again from chunks.jsonl)
'''

import json
import os
import sys

import faiss
import numpy as np

from rag.embeddings import CACHE_FILE, chunk_to_text, embed_query, embed_texts, usage_summary
from rag.ingestion import INDEX_DIR

# Set paths
INDEX_FILE = os.path.join(INDEX_DIR, 'faiss.index')
INDEX_CHUNKS_FILE = os.path.join(INDEX_DIR, 'index_chunks.jsonl')   # chunks in the SAME order as the vectors


# 1. Build the index: embed every chunk (cached) and add the vectors to FAISS
def build_index(chunks, client=None, cache_path=CACHE_FILE):
    texts = [chunk_to_text(chunk) for chunk in chunks]
    vectors = embed_texts(texts, client=client, cache_path=cache_path)

    index = faiss.IndexFlatIP(vectors.shape[1])    # dimension of the vectors, e.g. 512
    index.add(vectors)                             # vector i <-> chunks[i]
    return index


# 2. Save / load the index together with its chunks
#    (FAISS only stores vectors; the chunk texts and sources are kept in a JSONL file)
def save_index(index, chunks, index_path=INDEX_FILE, chunks_path=INDEX_CHUNKS_FILE):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, str(index_path))
    with open(chunks_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks)


def load_index(index_path=INDEX_FILE, chunks_path=INDEX_CHUNKS_FILE):
    index = faiss.read_index(str(index_path))
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]

    # the two files must belong together, otherwise search would return the wrong chunks
    if index.ntotal != len(chunks):
        raise ValueError(f"Index has {index.ntotal} vectors but there are {len(chunks)} chunks. "
                         f"Rebuild with: python -m rag.vector_store --rebuild")
    return index, chunks


# 3. Search: embed the question (1 Titan call, or 0 if cached) and return the top-k chunks
def search(question, index, chunks, top_k=3, client=None, cache_path=CACHE_FILE):
    query_vector = embed_query(question, client=client, cache_path=cache_path)
    scores, ids = index.search(np.array([query_vector]), min(top_k, index.ntotal))

    results = []
    for rank, (score, i) in enumerate(zip(scores[0], ids[0]), start=1):
        if i == -1:                                # FAISS uses -1 for "no result"
            continue
        chunk = chunks[i]
        results.append({
            "rank": rank,
            "score": float(score),                 # cosine similarity, higher = closer in meaning
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "title": chunk["title"],
            "text": chunk["text"],
        })
    return results


# Run this file directly: load the index (or build it) and try a few questions
if __name__ == "__main__":
    from rag.chunking import load_chunks
    from rag.embeddings import get_bedrock_client

    client = get_bedrock_client()

    if "--rebuild" in sys.argv or not os.path.exists(INDEX_FILE):
        chunks = load_chunks()
        index = build_index(chunks, client)
        save_index(index, chunks)
        print(f"Built FAISS index: {index.ntotal} vectors -> {INDEX_FILE}")
    else:
        index, chunks = load_index()
        print(f"Loaded FAISS index: {index.ntotal} vectors")

    questions = [
        "What is the deadline for filing a suspicious transaction report?",
        "people who rent out their bank account to criminals",
        "my phone suddenly lost signal and then money vanished",
    ]
    for question in questions:
        print(f"\nQ: {question}")
        for result in search(question, index, chunks, top_k=3, client=client):
            snippet = result["text"].replace("\n", " ")[:80]
            print(f"  {result['rank']}. {result['score']:.3f}  [{result['source']}] {snippet}...")

    print(f"\n{usage_summary()}")
