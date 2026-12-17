---
title: Retrieval Fundamentals for RAG
source: Study notes (authored for this project)
date: 2026-12-16
category: rag
---

# Retrieval Fundamentals for RAG

## Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) answers a question in two steps: first retrieve the most relevant passages from a document collection, then give those passages to a large language model as context and ask it to answer only from them, with citations. RAG reduces hallucination and lets the system use private or recent documents without retraining the model.

## Cosine similarity

Dense retrieval represents the query and each chunk as vectors. Cosine similarity measures the angle between two vectors: cos(q, d) = (q · d) / (‖q‖ ‖d‖). It ranges from -1 to 1. If all vectors are L2-normalised to unit length, cosine similarity equals the dot product, so searching a matrix of normalised embeddings is a single matrix-vector multiplication.

## TF-IDF

TF-IDF weights a term by how often it appears in a document (term frequency) and how rare it is across the collection (inverse document frequency): idf(t) = log(N / df(t)), where N is the number of documents and df(t) is the number of documents containing t. Rare, specific terms such as "mule" or "STR" get high weight; common words get low weight.

## BM25

BM25 is the standard keyword ranking function. For a query Q and document D:

score(D, Q) = Σ over terms t in Q of idf(t) · f(t, D) · (k1 + 1) / (f(t, D) + k1 · (1 − b + b · |D| / avgdl))

Here f(t, D) is the term frequency in D, |D| is the document length and avgdl is the average document length. The parameter k1 (typically 1.2 to 2.0) controls term-frequency saturation: the tenth occurrence of a word adds much less than the first. The parameter b (typically 0.75) controls length normalisation, so long documents are not favoured just for being long. BM25 uses idf(t) = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5)).

## Hybrid retrieval and Reciprocal Rank Fusion

Keyword search is strong on exact terms such as circular numbers, acronyms and amounts; dense search is strong on paraphrases and meaning. Hybrid retrieval combines both. Reciprocal Rank Fusion (RRF), introduced by Cormack, Clarke and Büttcher in 2009, merges ranked lists without needing comparable scores: RRF(d) = Σ over rankers r of 1 / (k + rank_r(d)), with k usually set to 60. A document ranked highly by several retrievers rises to the top.

## Re-ranking

A bi-encoder embeds query and document separately, which is fast and allows precomputed indexes. A cross-encoder reads the query and a candidate passage together and outputs a relevance score; it is more accurate but too slow to run over the whole collection, so it is used to re-rank the top 20 to 50 candidates from the first stage.

## Evaluation

Recall@k is the fraction of questions for which a relevant chunk appears in the top k results. Mean Reciprocal Rank (MRR) is the average of 1 / rank of the first relevant result. Faithfulness checks whether every claim in the answer is supported by the retrieved context, and answer relevance checks whether the answer actually addresses the question.
