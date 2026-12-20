'''
This module handles hybrid search: keyword search + semantic search, combined with RRF.

    question ──► BM25 (same words)            ──► top 10 ─┐
             └─► Titan + FAISS (same meaning) ──► top 10 ─┴─► RRF ──► top-k chunks

Why both: BM25 is strong on exact terms ("STR", "1930", "PMLA"), Titan is strong on meaning
("rent out my account" finds the money mule note).

BM25 score of a chunk = sum over the question words of
    idf(word) * count * (k1 + 1) / (count + k1 * (1 - b + b * chunk length / average length))
    - idf: rare words count more than common words
    - k1:  the 10th time a word appears adds much less than the 1st
    - b:   long chunks are not favoured just for being long

RRF (Reciprocal Rank Fusion) score of a chunk = sum over both lists of 1 / (60 + rank)
    It uses ranks, not scores, because BM25 scores and cosine scores have different scales.

BM25 and RRF run on this machine and cost $0. Hybrid search needs one Titan call per new question,
the same as semantic search.
'''

import math
import re
from collections import Counter

from rag.embeddings import CACHE_FILE, chunk_to_text
from rag.vector_store import search

# Settings (the usual values from the literature, not tuned on our data)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
CANDIDATES = 10            # how many results each search gives to RRF

# Common words say nothing about the topic, so they are not counted
STOP_WORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "before", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "i", "if", "in", "is", "it", "its", "may", "me", "must", "my",
    "not", "of", "on", "or", "should", "so", "than", "that", "the", "their", "them", "then",
    "there", "they", "this", "to", "was", "we", "what", "when", "where", "which", "who", "why",
    "will", "with", "you", "your",
}


# 1. Text -> list of useful words ("accounts" and "account" count as the same word)
def get_words(text):
    words = re.findall(r"\w+", text.lower())
    return [word.rstrip("s") or word for word in words if word not in STOP_WORDS]


# 2. Keyword search with BM25. Chunks without any question word are left out.
#    (word counts are made again for every question: a few milliseconds for 56 chunks)
def keyword_search(question, chunks, top_k=3):
    counts = [Counter(get_words(chunk_to_text(chunk))) for chunk in chunks]
    lengths = [sum(count.values()) for count in counts]
    average_length = sum(lengths) / len(lengths)

    scores = [0.0] * len(chunks)
    for word in set(get_words(question)):
        df = sum(1 for count in counts if word in count)       # in how many chunks is this word
        idf = math.log(1 + (len(chunks) - df + 0.5) / (df + 0.5))
        for i, count in enumerate(counts):
            if word in count:
                length_part = 1 - BM25_B + BM25_B * lengths[i] / average_length
                scores[i] += idf * count[word] * (BM25_K1 + 1) / (count[word] + BM25_K1 * length_part)

    order = sorted((i for i in range(len(chunks)) if scores[i] > 0), key=lambda i: -scores[i])
    results = []
    for rank, i in enumerate(order[:top_k], start=1):
        results.append({
            "rank": rank,
            "bm25_score": scores[i],
            "chunk_id": chunks[i]["chunk_id"],
            "source": chunks[i]["source"],
            "title": chunks[i]["title"],
            "text": chunks[i]["text"],
        })
    return results


# 3. RRF: combine ranked lists of chunk ids -> {chunk_id: score}
def rrf_scores(ranked_lists, k=RRF_K):
    scores = {}
    for ranked_list in ranked_lists:
        for rank, chunk_id in enumerate(ranked_list, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
    return scores


# 4. Hybrid search. Same output as vector_store.search, plus "rrf_score" (used for the order).
#    "score" is still the cosine similarity, because MIN_SCORE is a cosine threshold.
def hybrid_search(question, index, chunks, top_k=3, client=None, cache_path=CACHE_FILE):
    # all chunks, so we also know the cosine of chunks that only BM25 found
    semantic = search(question, index, chunks, top_k=len(chunks), client=client, cache_path=cache_path)
    keyword = keyword_search(question, chunks, top_k=CANDIDATES)

    fused = rrf_scores([
        [result["chunk_id"] for result in semantic[:CANDIDATES]],
        [result["chunk_id"] for result in keyword],
    ])
    found = [{**result, "rrf_score": fused[result["chunk_id"]]}
             for result in semantic if result["chunk_id"] in fused]
    found.sort(key=lambda result: -result["rrf_score"])        # equal: the higher cosine stays first

    for rank, result in enumerate(found[:top_k], start=1):
        result["rank"] = rank
    return found[:top_k]


# 5. Best cosine in a list of results (the first hybrid result does not always have the highest one)
def best_score(results):
    return max((result["score"] for result in results), default=0.0)
