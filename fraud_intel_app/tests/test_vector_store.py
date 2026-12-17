'''
Tests for vector_store.py. They use a fake Bedrock client, so they never call AWS.
The fake client is in fake_bedrock.py.
'''

import pytest

from rag import embeddings
from rag.vector_store import build_index, load_index, save_index, search
from tests.fake_bedrock import CHUNKS, KeywordBedrockClient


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
