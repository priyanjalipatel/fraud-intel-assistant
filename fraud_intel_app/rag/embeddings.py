'''
Phase 3 - Embeddings with Amazon Bedrock Titan Text Embeddings v2.

Input : chunks (Phase 2)          e.g. "A money mule is a person whose bank account ..."
Output: a float32 matrix (n_chunks, dim), every row L2-normalised (length 1)

Why Titan (and not a local model like sentence-transformers)?
    - The app will run on AWS. A local model needs torch in the container (>1 GB image,
      slow cold starts on Lambda). Titan is an API call through boto3, already in the stack.
    - Captures MEANING, so "people who rent out their bank account" finds "money mule".

Keeping the AWS bill near zero (price: $0.02 per 1M input tokens, see PRICE_PER_1K_TOKENS):
    1. Disk cache  - every text is embedded ONCE. Re-runs read index_store/embedding_cache.json
                     and cost nothing. Only new or edited chunks are sent to AWS.
    2. Token budget - each embedder refuses to send more than `max_tokens` per run. The check
                     happens BEFORE calling AWS, so a bug (e.g. a loop) cannot run up a bill.
    3. --estimate  - `python -m rag.embeddings --estimate` prints tokens + dollars, calls nothing.
    4. Tests use a fake client, so `pytest` never touches AWS.
    Note: the price depends on INPUT TOKENS only. dimensions=256/512/1024 does not change it.

Needs: AWS credentials, a region where the model is enabled in the Bedrock console,
and the IAM permission bedrock:InvokeModel on this model.

Why normalise every vector to length 1?
    cosine(q, d) = (q · d) / (‖q‖ ‖d‖)   and if ‖q‖ = ‖d‖ = 1   ->   cosine(q, d) = q · d
    So searching ALL chunks is a single matrix-vector product:  scores = E @ q   (Phase 4)

Run:  cd fraud_intel_app && uv run python -m rag.embeddings --estimate   # free, no AWS call
      cd fraud_intel_app && uv run python -m rag.embeddings              # real run (cached)
'''

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np

from rag.chunking import Chunk
from rag.ingestion import INDEX_DIR

logger = logging.getLogger(__name__)

MODEL_ID = "amazon.titan-embed-text-v2:0"
DIMENSIONS = 512
PRICE_PER_1K_TOKENS = 0.00002          # USD, on-demand, standard regions (check Bedrock pricing)
MAX_TOKENS_PER_RUN = 100_000           # ≈ $0.002. The whole corpus is ≈ 7,000 tokens.
CACHE_FILE = INDEX_DIR / "embedding_cache.json"


class BudgetExceededError(RuntimeError):
    """Raised before calling AWS when a request would go over the token budget."""


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Divide every row by its length. All-zero rows stay zero (no division by 0)."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


def chunk_to_text(chunk: Chunk, with_title: bool = True) -> str:
    """Text that actually gets embedded.

    'Contextual chunk header': prepending the document title gives every chunk its topic,
    even a chunk like "Key reports filed with FIU-IND" or one that starts mid-section.
    """
    return f"{chunk.title}\n{chunk.text}" if with_title else chunk.text


def estimate_tokens(text: str) -> int:
    """Rough upper-side guess: English is ≈ 4 characters per token. Used for the budget check."""
    return len(text) // 4 + 1


def estimate_cost(texts: list[str]) -> tuple[int, float]:
    """(estimated tokens, estimated USD) to embed `texts`, without calling AWS."""
    tokens = sum(estimate_tokens(t) for t in texts)
    return tokens, tokens / 1000 * PRICE_PER_1K_TOKENS


class TitanEmbedder:
    """Calls Bedrock's InvokeModel API, one text per request (Titan v2 takes one input).

    - cache_path: JSON file of already-embedded texts (None = no cache, used by tests).
    - max_tokens: budget for THIS embedder object; going over raises BudgetExceededError.
    - client: inject a fake boto3 client so tests run offline.
    """

    def __init__(self, model_id: str = MODEL_ID, dimensions: int = DIMENSIONS,
                 region: str | None = None, client=None,
                 cache_path: str | Path | None = CACHE_FILE,
                 max_tokens: int = MAX_TOKENS_PER_RUN) -> None:
        if dimensions not in (256, 512, 1024):
            raise ValueError("Titan v2 supports dimensions 256, 512 or 1024")
        self.model_id = model_id
        self.dim = dimensions
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self._client = client
        self.max_tokens = max_tokens
        self.tokens_used = 0            # real count, from Titan's response
        self.api_calls = 0
        self.cache_hits = 0
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, list[float]] = {}
        if self.cache_path and self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ AWS
    @property
    def client(self):
        """Created on first use, so importing this module never needs AWS credentials."""
        if self._client is None:
            import boto3
            from botocore.config import Config
            self._client = boto3.client(
                "bedrock-runtime", region_name=self.region,
                config=Config(retries={"max_attempts": 5, "mode": "adaptive"}),  # backoff on throttling
            )
        return self._client

    def _embed_one(self, text: str) -> list[float]:
        body = {"inputText": text, "dimensions": self.dim, "normalize": True}
        response = self.client.invoke_model(
            modelId=self.model_id, body=json.dumps(body),
            contentType="application/json", accept="application/json",
        )
        payload = json.loads(response["body"].read())
        self.api_calls += 1
        self.tokens_used += int(payload.get("inputTextTokenCount", estimate_tokens(text)))
        return payload["embedding"]

    # ------------------------------------------------------------------ cache
    def _key(self, text: str) -> str:
        """Same text + same model + same dimensions -> same key. Anything else -> new key."""
        return hashlib.sha256(f"{self.model_id}|{self.dim}|{text}".encode()).hexdigest()

    def _save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

    # ------------------------------------------------------------------ public API
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a (len(texts), dim) float32 matrix with unit-length rows.

        Cached texts cost nothing. For the rest, the budget is checked BEFORE any AWS call.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        keys = [self._key(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in self._cache}
        self.cache_hits += len(texts) - len(missing)

        needed = sum(estimate_tokens(t) for t in missing.values())
        if self.tokens_used + needed > self.max_tokens:
            raise BudgetExceededError(
                f"Embedding {len(missing)} new texts needs ≈{needed:,} tokens; "
                f"used {self.tokens_used:,} of max_tokens={self.max_tokens:,}. Nothing was sent."
            )

        try:
            for key, text in missing.items():
                self._cache[key] = self._embed_one(text)
        finally:
            if missing:
                self._save_cache()           # keep what we paid for, even if a call fails
        return l2_normalize(np.array([self._cache[k] for k in keys], dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        """Return a (dim,) unit vector. Titan embeds queries and documents the same way."""
        return self.embed_documents([text])[0]

    def usage(self) -> str:
        cost = self.tokens_used / 1000 * PRICE_PER_1K_TOKENS
        return (f"AWS calls: {self.api_calls}, cache hits: {self.cache_hits}, "
                f"tokens: {self.tokens_used:,}, cost ≈ ${cost:.6f}")


if __name__ == "__main__":
    import sys
    import time

    from rag.chunking import load_chunks

    logging.basicConfig(level=logging.WARNING)
    chunks = load_chunks()
    texts = [chunk_to_text(c) for c in chunks]
    queries = [
        "What is the deadline for filing a suspicious transaction report?",
        "people who rent out their bank account to criminals",              # paraphrase of 'mule'
        "my phone suddenly lost signal and then money vanished",             # paraphrase of SIM swap
    ]

    if "--estimate" in sys.argv:
        tokens, dollars = estimate_cost(texts + queries)
        print(f"{len(texts)} chunks + {len(queries)} queries ≈ {tokens:,} tokens ≈ ${dollars:.6f} "
              f"(first run only; cached texts are free). No AWS call made.")
        sys.exit(0)

    embedder = TitanEmbedder()
    t0 = time.perf_counter()
    matrix = embedder.embed_documents(texts)
    print(f"Titan v2: matrix {matrix.shape}, built in {time.perf_counter() - t0:.1f}s")

    for query in queries:
        scores = matrix @ embedder.embed_query(query)       # cosine, because unit vectors
        print(f"\nQ: {query}")
        for rank, i in enumerate(np.argsort(-scores)[:2], start=1):
            snippet = chunks[i].text.replace("\n", " ")[:85]
            print(f"  {rank}. {scores[i]:.3f}  [{chunks[i].source}] {snippet}...")

    print(f"\n{embedder.usage()}")
