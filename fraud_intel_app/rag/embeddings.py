'''
This module handles Phase 3 (embeddings) of the RAG pipeline.
It turns every chunk into a vector with Amazon Bedrock Titan Text Embeddings v2,
so that chunks with a similar MEANING get similar vectors
("people who rent out their bank account" finds the "money mule" note).

Why Titan: the app will run on AWS. A local model would need torch in the container
(>1 GB, slow Lambda cold starts). Titan is one boto3 call.

Keeping the AWS bill near zero (price: $0.02 per 1M input tokens, see docs/BEDROCK_COSTS.md):
    1. Cache       - every text is embedded ONCE and saved in index_store/embedding_cache.json.
                     Re-runs read the cache and cost nothing. Only new or edited chunks go to AWS.
    2. Token budget - a run stops BEFORE calling AWS if it would go over MAX_TOKENS_PER_RUN.
    3. --estimate  - prints tokens + dollars, without calling AWS.
    4. Tests use a fake client, so pytest never calls AWS.

Every vector is normalised to length 1, so cosine similarity = dot product,
and searching all chunks is one matrix product: scores = matrix @ query_vector.

Needs: AWS credentials, Titan v2 enabled in the Bedrock console, IAM permission bedrock:InvokeModel.

Run: cd fraud_intel_app && uv run python -m rag.embeddings --estimate   (free, no AWS call)
     cd fraud_intel_app && uv run python -m rag.embeddings              (real run, cached)
'''

import hashlib
import json
import os
import sys
import time

import numpy as np

from rag.ingestion import INDEX_DIR

# Settings
MODEL_ID = "amazon.titan-embed-text-v2:0"
DIMENSIONS = 512                       # Titan v2 allows 256, 512 or 1024 (the price is the same)
PRICE_PER_1K_TOKENS = 0.00002          # USD, US on-demand price; check the Mumbai row on the pricing page
MAX_TOKENS_PER_RUN = 100_000           # about $0.002. The whole corpus is about 7,000 tokens.
CACHE_FILE = os.path.join(INDEX_DIR, 'embedding_cache.json')

# What this run has used so far (printed at the end, and used for the budget check)
usage = {"api_calls": 0, "cache_hits": 0, "tokens": 0}


def reset_usage():
    usage["api_calls"] = 0
    usage["cache_hits"] = 0
    usage["tokens"] = 0


# 1. Bedrock client (created only when needed, so importing this file needs no AWS login)
def get_bedrock_client():
    import boto3
    from botocore.config import Config
    region = os.getenv("AWS_REGION", "ap-south-1")              # Mumbai
    retry_config = Config(retries={"max_attempts": 5, "mode": "adaptive"})   # wait and retry if throttled
    return boto3.client("bedrock-runtime", region_name=region, config=retry_config)


# 2. Text that gets embedded: document title + chunk text
#    (the title gives every chunk its topic, even a chunk that starts mid-section)
def chunk_to_text(chunk):
    return f"{chunk['title']}\n{chunk['text']}"


# 3. Divide every row by its length, so every vector has length 1 (zero rows stay zero)
def normalize_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


# 4. Cost estimate without calling AWS (English is about 4 characters per token)
def estimate_tokens(text):
    return len(text) // 4 + 1


def estimate_cost(texts):
    tokens = sum(estimate_tokens(text) for text in texts)
    dollars = tokens / 1000 * PRICE_PER_1K_TOKENS
    return tokens, dollars


# 5. Cache: {key: vector}. The key changes if the text, model or dimensions change.
def make_cache_key(text, dimensions=DIMENSIONS):
    return hashlib.sha256(f"{MODEL_ID}|{dimensions}|{text}".encode()).hexdigest()


def load_cache(path=CACHE_FILE):
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache, path=CACHE_FILE):
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f)


# 6. One call to Titan for one text (Titan v2 takes one text per request)
def embed_one(text, client, dimensions=DIMENSIONS):
    body = {"inputText": text, "dimensions": dimensions, "normalize": True}
    response = client.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    result = json.loads(response["body"].read())

    usage["api_calls"] += 1
    usage["tokens"] += int(result.get("inputTextTokenCount", estimate_tokens(text)))
    return result["embedding"]


# 7. Embed many texts -> matrix (len(texts), dimensions), every row length 1
#    Cached texts cost nothing. The budget is checked BEFORE anything is sent to AWS.
def embed_texts(texts, client=None, cache_path=CACHE_FILE, dimensions=DIMENSIONS,
                max_tokens=MAX_TOKENS_PER_RUN):
    if dimensions not in [256, 512, 1024]:
        raise ValueError("Titan v2 supports dimensions 256, 512 or 1024")
    if not texts:
        return np.zeros((0, dimensions), dtype=np.float32)

    cache = load_cache(cache_path)
    keys = [make_cache_key(text, dimensions) for text in texts]

    # texts that are not in the cache yet (a duplicate text is only sent once)
    missing = {}
    for key, text in zip(keys, texts):
        if key not in cache:
            missing[key] = text
    usage["cache_hits"] += len(texts) - len(missing)

    # budget check before calling AWS
    needed = sum(estimate_tokens(text) for text in missing.values())
    if usage["tokens"] + needed > max_tokens:
        raise RuntimeError(
            f"Budget exceeded: {len(missing)} new texts need about {needed:,} tokens, "
            f"already used {usage['tokens']:,} of {max_tokens:,}. Nothing was sent to AWS."
        )

    if missing:
        if client is None:
            client = get_bedrock_client()
        try:
            for key, text in missing.items():
                cache[key] = embed_one(text, client, dimensions)
        finally:
            save_cache(cache, cache_path)    # keep what we already paid for, even if a call fails

    return normalize_rows([cache[key] for key in keys])


def embed_query(query, client=None, cache_path=CACHE_FILE, dimensions=DIMENSIONS):
    return embed_texts([query], client, cache_path, dimensions)[0]


def usage_summary():
    cost = usage["tokens"] / 1000 * PRICE_PER_1K_TOKENS
    return (f"AWS calls: {usage['api_calls']}, cache hits: {usage['cache_hits']}, "
            f"tokens: {usage['tokens']:,}, cost ≈ ${cost:.6f}")


# Run this file directly: embed all chunks and try a few questions
if __name__ == "__main__":
    from rag.chunking import load_chunks

    chunks = load_chunks()
    texts = [chunk_to_text(chunk) for chunk in chunks]
    queries = [
        "What is the deadline for filing a suspicious transaction report?",
        "people who rent out their bank account to criminals",      # 'mule' in other words
        "my phone suddenly lost signal and then money vanished",     # 'SIM swap' in other words
    ]

    if "--estimate" in sys.argv:
        tokens, dollars = estimate_cost(texts + queries)
        print(f"{len(texts)} chunks + {len(queries)} queries ≈ {tokens:,} tokens ≈ ${dollars:.6f} "
              f"(first run only; cached texts are free). No AWS call made.")
        sys.exit(0)

    client = get_bedrock_client()
    start = time.perf_counter()
    matrix = embed_texts(texts, client)
    print(f"Titan v2: matrix {matrix.shape}, built in {time.perf_counter() - start:.1f}s")

    for query in queries:
        scores = matrix @ embed_query(query, client)       # cosine, because all vectors have length 1
        print(f"\nQ: {query}")
        for rank, i in enumerate(np.argsort(-scores)[:2], start=1):
            snippet = chunks[i]["text"].replace("\n", " ")[:85]
            print(f"  {rank}. {scores[i]:.3f}  [{chunks[i]['source']}] {snippet}...")

    print(f"\n{usage_summary()}")
