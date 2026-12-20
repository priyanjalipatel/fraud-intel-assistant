'''
Tests for hybrid_search.py. They use a fake Bedrock client, so they never call AWS.
'''

import math

import pytest

from rag import embeddings
from rag.hybrid_search import best_score, get_words, hybrid_search, keyword_search, rrf_scores
from rag.vector_store import build_index
from tests.fake_bedrock import CHUNKS, KeywordBedrockClient, make_chunk


@pytest.fixture(autouse=True)
def clean_usage():
    embeddings.reset_usage()


def test_get_words_drops_common_words_and_plural_s():
    assert get_words("What are the mule accounts?") == ["mule", "account"]


def test_keyword_search_finds_exact_words_only():
    results = keyword_search("upi pin", CHUNKS)
    assert [r["source"] for r in results] == ["upi.md"]
    assert keyword_search("zebra", CHUNKS) == []
    assert keyword_search("what is the", CHUNKS) == []


def test_bm25_score_by_hand():
    chunks = [make_chunk(0, "a.md", "str str pin"), make_chunk(1, "b.md", "pin card bank")]
    # every chunk also has the title word "note": 4 words each, so the length part is 1
    expected = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5)) * 2 * 2.5 / (2 + 1.5)
    assert keyword_search("STR", chunks)[0]["bm25_score"] == pytest.approx(expected)


def test_rare_word_beats_common_word():
    chunks = [make_chunk(0, "a.md", "bank pmla"), make_chunk(1, "b.md", "bank card"),
              make_chunk(2, "c.md", "bank loan")]
    assert keyword_search("bank pmla", chunks)[0]["source"] == "a.md"


def test_rrf_by_hand():
    scores = rrf_scores([["a", "b"], ["b", "c"]])
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)       # in both lists: wins
    assert scores["c"] == pytest.approx(1 / 62)
    assert max(scores, key=scores.get) == "b"


# A client where the meaning vectors prefer upi.md, whatever the words say
def test_hybrid_uses_both_lists(monkeypatch):
    def fake_semantic(question, index, chunks, top_k, client, cache_path):
        order = [(1, 0.6), (2, 0.5), (0, 0.1)]
        return [{"rank": n, "score": score, "chunk_id": chunks[i]["chunk_id"], "source": chunks[i]["source"],
                 "title": "Note", "text": chunks[i]["text"]} for n, (i, score) in enumerate(order, start=1)]
    monkeypatch.setattr("rag.hybrid_search.search", fake_semantic)

    results = hybrid_search("suspicious transaction", None, CHUNKS, top_k=3)
    assert results[0]["source"] == "str.md"                    # semantic #2 + keyword #1 beats semantic #1
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert results[0]["score"] == 0.5                          # still the cosine
    assert best_score(results) == 0.6                          # not the first result


def test_hybrid_makes_one_titan_call_per_question():
    client = KeywordBedrockClient()
    index = build_index(CHUNKS, client=client, cache_path=None)
    calls = client.calls
    results = hybrid_search("mule account", index, CHUNKS, top_k=2, client=client, cache_path=None)
    assert client.calls == calls + 1
    assert len(results) == 2
    assert results[0]["source"] == "mules.md"


def test_best_score_of_nothing_is_zero():
    assert best_score([]) == 0.0
