'''
Tests for embeddings.py. They use a fake Bedrock client, so they never call AWS and cost nothing.
'''

import io
import json

import numpy as np
import pytest

from rag import embeddings
from rag.embeddings import (
    chunk_to_text,
    embed_query,
    embed_texts,
    estimate_cost,
    normalize_rows,
    usage,
    usage_summary,
)


# Pretends to be boto3's bedrock-runtime client and remembers every request
class FakeBedrockClient:
    def __init__(self):
        self.requests = []

    def invoke_model(self, modelId, body, contentType, accept):
        request = json.loads(body)
        self.requests.append((modelId, request))
        vector = [float(len(request["inputText"]))] + [1.0] * (request["dimensions"] - 1)
        result = {"embedding": vector, "inputTextTokenCount": len(request["inputText"].split())}
        return {"body": io.BytesIO(json.dumps(result).encode())}


# Every test starts with a clean usage counter
@pytest.fixture(autouse=True)
def clean_usage():
    embeddings.reset_usage()


# basics
def test_normalize_rows_gives_unit_rows_and_keeps_zero_rows():
    m = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(m, [[0.6, 0.8], [0.0, 0.0]])


def test_titan_request_format_and_unit_vectors():
    fake = FakeBedrockClient()
    matrix = embed_texts(["abc", "abcdef"], client=fake, cache_path=None, dimensions=256)

    assert matrix.shape == (2, 256) and matrix.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-6)
    assert fake.requests[0] == ("amazon.titan-embed-text-v2:0",
                                {"inputText": "abc", "dimensions": 256, "normalize": True})


def test_query_is_one_unit_vector():
    q = embed_query("mule accounts", client=FakeBedrockClient(), cache_path=None)
    assert q.shape == (512,)
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-6)


def test_empty_input_does_not_call_aws():
    fake = FakeBedrockClient()
    assert embed_texts([], client=fake, cache_path=None, dimensions=256).shape == (0, 256)
    assert fake.requests == []


def test_wrong_dimension_is_rejected():
    with pytest.raises(ValueError):
        embed_texts(["x"], client=FakeBedrockClient(), cache_path=None, dimensions=300)


def test_chunk_to_text_puts_title_first():
    chunk = {"title": "Money Mules", "text": "Body."}
    assert chunk_to_text(chunk) == "Money Mules\nBody."


# saving credits
def test_cache_means_each_text_is_paid_for_once(tmp_path):
    fake = FakeBedrockClient()
    cache = tmp_path / "cache.json"
    first = embed_texts(["mule account", "upi pin", "mule account"], client=fake, cache_path=cache)
    assert len(fake.requests) == 2                    # the duplicate was sent only once

    again = embed_texts(["upi pin", "mule account"], client=fake, cache_path=cache)
    assert len(fake.requests) == 2                    # everything cached: no new AWS call
    np.testing.assert_allclose(again, first[[1, 0]])


def test_cache_survives_restart(tmp_path):
    cache = tmp_path / "cache.json"
    embed_texts(["mule account"], client=FakeBedrockClient(), cache_path=cache)

    fake = FakeBedrockClient()                        # like a new run with a new client
    embed_texts(["mule account"], client=fake, cache_path=cache)
    assert fake.requests == []


def test_cache_key_includes_dimensions(tmp_path):
    cache = tmp_path / "cache.json"
    embed_texts(["x"], client=FakeBedrockClient(), cache_path=cache, dimensions=256)

    fake = FakeBedrockClient()
    vectors = embed_texts(["x"], client=fake, cache_path=cache, dimensions=512)
    assert len(fake.requests) == 1 and vectors.shape == (1, 512)   # 256-dim vector not reused


def test_budget_stops_before_any_aws_call():
    fake = FakeBedrockClient()
    with pytest.raises(RuntimeError, match="Nothing was sent"):
        embed_texts(["a long chunk about money mules " * 5], client=fake, cache_path=None,
                    max_tokens=10)
    assert fake.requests == []


def test_usage_counts_real_tokens():
    embed_texts(["one two three", "four five"], client=FakeBedrockClient(), cache_path=None)
    assert usage["api_calls"] == 2 and usage["tokens"] == 5
    assert "cost ≈ $0.000000" in usage_summary()


def test_estimate_cost_without_calling_aws():
    tokens, dollars = estimate_cost(["x" * 400, "y" * 400])     # about 100 tokens each
    assert tokens == 202
    assert dollars == pytest.approx(202 / 1000 * 0.00002)
