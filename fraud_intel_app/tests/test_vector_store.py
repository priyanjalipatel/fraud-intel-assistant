'''
Tests for vector_store.py. They use a fake Bedrock client, so they never call AWS.
The fake turns words into vectors, so texts that share words get similar vectors.
'''

import hashlib
import io
import json

import pytest

from rag import embeddings
from rag.vector_store import build_index, load_index, save_index, search


# Fake Titan: every word adds 1 to one position of the vector (picked by a hash of the word)
class KeywordBedrockClient:
    def __init__(self):
        self.calls = 0

    def invoke_model(self, modelId, body, contentType, accept):
        self.calls += 1
        request = json.loads(body)
        vector = [0.0] * request["dimensions"]
        for word in request["inputText"].lower().split():
            position = int(hashlib.md5(word.encode()).hexdigest(), 16) % request["dimensions"]
            vector[position] += 1.0
        result = {"embedding": vector, "inputTextTokenCount": len(request["inputText"].split())}
        return {"body": io.BytesIO(json.dumps(result).encode())}


def make_chunk(i, source, text):
    return {"chunk_id": f"doc{i}-000", "doc_id": f"doc{i}", "chunk_index": 0, "text": text,
            "start_char": 0, "end_char": len(text), "source": source, "title": "Note",
            "date": None, "metadata": {}}


CHUNKS = [
    make_chunk(0, "mules.md", "money mule account receives stolen money"),
    make_chunk(1, "upi.md", "upi pin is needed to send money"),
    make_chunk(2, "str.md", "suspicious transaction report filed with fiu"),
]


@pytest.fixture(autouse=True)
def clean_usage():
    embeddings.reset_usage()


def test_build_index_has_one_vector_per_chunk():
    index = build_index(CHUNKS, client=KeywordBedrockClient(), cache_path=None)
    assert index.ntotal == 3
    assert index.d == 512


def test_search_finds_the_right_chunk_first():
    client = KeywordBedrockClient()
    index = build_index(CHUNKS, client=client, cache_path=None)

    results = search("mule account", index, CHUNKS, top_k=2, client=client, cache_path=None)
    assert len(results) == 2
    assert results[0]["source"] == "mules.md"
    assert results[0]["score"] >= results[1]["score"]           # best match first
    assert [r["rank"] for r in results] == [1, 2]


def test_top_k_larger_than_index_returns_all_chunks():
    client = KeywordBedrockClient()
    index = build_index(CHUNKS, client=client, cache_path=None)
    results = search("money", index, CHUNKS, top_k=10, client=client, cache_path=None)
    assert len(results) == 3


def test_save_and_load_give_the_same_results(tmp_path):
    client = KeywordBedrockClient()
    index = build_index(CHUNKS, client=client, cache_path=None)
    save_index(index, CHUNKS, tmp_path / "faiss.index", tmp_path / "chunks.jsonl")

    loaded_index, loaded_chunks = load_index(tmp_path / "faiss.index", tmp_path / "chunks.jsonl")
    assert loaded_chunks == CHUNKS
    before = search("upi pin", index, CHUNKS, client=client, cache_path=None)
    after = search("upi pin", loaded_index, loaded_chunks, client=client, cache_path=None)
    assert before == after


def test_load_refuses_index_and_chunks_that_do_not_match(tmp_path):
    index = build_index(CHUNKS, client=KeywordBedrockClient(), cache_path=None)
    save_index(index, CHUNKS[:2], tmp_path / "faiss.index", tmp_path / "chunks.jsonl")
    with pytest.raises(ValueError, match="Rebuild"):
        load_index(tmp_path / "faiss.index", tmp_path / "chunks.jsonl")


def test_cached_question_does_not_call_aws_again(tmp_path):
    client = KeywordBedrockClient()
    cache = tmp_path / "cache.json"
    index = build_index(CHUNKS, client=client, cache_path=cache)
    search("mule account", index, CHUNKS, client=client, cache_path=cache)
    calls = client.calls

    search("mule account", index, CHUNKS, client=client, cache_path=cache)
    assert client.calls == calls                                  # same question: free
