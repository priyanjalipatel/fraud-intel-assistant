'''Phase 3 tests: Titan embedder with a fake Bedrock client (runs offline, never calls AWS).'''

import io
import json

import numpy as np
import pytest

from rag.chunking import Chunk
from rag.embeddings import (
    BudgetExceededError,
    TitanEmbedder,
    chunk_to_text,
    estimate_cost,
    l2_normalize,
)


class FakeBedrockClient:
    """Pretends to be boto3's bedrock-runtime client and records every request."""

    def __init__(self):
        self.requests = []

    def invoke_model(self, modelId, body, contentType, accept):
        request = json.loads(body)
        self.requests.append((modelId, request))
        vector = [float(len(request["inputText"]))] + [1.0] * (request["dimensions"] - 1)
        payload = {"embedding": vector, "inputTextTokenCount": len(request["inputText"].split())}
        return {"body": io.BytesIO(json.dumps(payload).encode())}


def make_embedder(fake, **kwargs) -> TitanEmbedder:
    kwargs.setdefault("cache_path", None)            # never touch the real cache in tests
    return TitanEmbedder(client=fake, **kwargs)


# ---------------------------------------------------------------- basics
def test_l2_normalize_unit_rows_and_safe_zero_rows():
    m = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(m, [[0.6, 0.8], [0.0, 0.0]])


def test_titan_builds_correct_requests_and_normalises():
    fake = FakeBedrockClient()
    matrix = make_embedder(fake, dimensions=256).embed_documents(["abc", "abcdef"])

    assert matrix.shape == (2, 256) and matrix.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-6)
    assert fake.requests[0] == ("amazon.titan-embed-text-v2:0",
                                {"inputText": "abc", "dimensions": 256, "normalize": True})


def test_titan_query_is_one_unit_vector():
    q = make_embedder(FakeBedrockClient()).embed_query("mule accounts")
    assert q.shape == (512,)
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-6)


def test_titan_empty_input_gives_empty_matrix_without_calling_aws():
    fake = FakeBedrockClient()
    assert make_embedder(fake, dimensions=256).embed_documents([]).shape == (0, 256)
    assert fake.requests == []


def test_titan_rejects_unsupported_dimension():
    with pytest.raises(ValueError):
        make_embedder(FakeBedrockClient(), dimensions=300)


def test_chunk_to_text_prepends_title():
    chunk = Chunk(chunk_id="a-000", doc_id="a", chunk_index=0, text="Body.", start_char=0,
                  end_char=5, source="a.md", title="Money Mules")
    assert chunk_to_text(chunk) == "Money Mules\nBody."
    assert chunk_to_text(chunk, with_title=False) == "Body."


# ---------------------------------------------------------------- saving credits
def test_cache_means_each_text_is_paid_for_once(tmp_path):
    fake = FakeBedrockClient()
    emb = make_embedder(fake, cache_path=tmp_path / "cache.json")
    first = emb.embed_documents(["mule account", "upi pin", "mule account"])   # duplicate inside
    assert len(fake.requests) == 2                    # the duplicate was not sent twice

    again = emb.embed_documents(["upi pin", "mule account"])
    assert len(fake.requests) == 2                    # all cached: no new AWS call
    np.testing.assert_allclose(again, first[[1, 0]])


def test_cache_survives_restart(tmp_path):
    path = tmp_path / "cache.json"
    make_embedder(FakeBedrockClient(), cache_path=path).embed_documents(["mule account"])

    fake = FakeBedrockClient()                        # a new process, a new client
    make_embedder(fake, cache_path=path).embed_documents(["mule account"])
    assert fake.requests == []


def test_cache_key_includes_dimensions(tmp_path):
    path = tmp_path / "cache.json"
    make_embedder(FakeBedrockClient(), cache_path=path, dimensions=256).embed_documents(["x"])
    fake = FakeBedrockClient()
    vec = make_embedder(fake, cache_path=path, dimensions=512).embed_documents(["x"])
    assert len(fake.requests) == 1 and vec.shape == (1, 512)   # 256-dim vector not reused


def test_budget_stops_before_any_aws_call():
    fake = FakeBedrockClient()
    emb = make_embedder(fake, max_tokens=10)
    with pytest.raises(BudgetExceededError, match="Nothing was sent"):
        emb.embed_documents(["a long chunk about money mules " * 5])
    assert fake.requests == []


def test_usage_counts_real_tokens_and_cost():
    emb = make_embedder(FakeBedrockClient())
    emb.embed_documents(["one two three", "four five"])
    assert (emb.api_calls, emb.tokens_used) == (2, 5)
    assert "cost ≈ $0.000000" in emb.usage()


def test_estimate_cost_without_calling_aws():
    tokens, dollars = estimate_cost(["x" * 400, "y" * 400])     # ≈ 100 tokens each
    assert tokens == 202
    assert dollars == pytest.approx(202 / 1000 * 0.00002)
