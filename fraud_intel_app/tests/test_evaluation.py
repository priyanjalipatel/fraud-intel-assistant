'''
Tests for evaluation.py. They use a fake Bedrock client, so they never call AWS.
They also check the labelled questions themselves against the real notes.
'''

import pytest

from rag import embeddings, generation
from rag.chunking import chunk_documents
from rag.evaluation import (
    check_threshold,
    evaluate_answers,
    evaluate_search,
    has_expected,
    is_relevant,
    load_questions,
    mean_reciprocal_rank,
    recall_at_k,
    split_rows,
    suggest_threshold,
    summarize_answers,
)
from rag.guardrails import check_question
from rag.ingestion import load_directory
from rag.vector_store import build_index
from tests.fake_bedrock import CHUNKS, KeywordBedrockClient

ITEMS = [
    {"question": "mule account", "source": "mules.md", "evidence": "stolen money", "expected": ["job offers"]},
    {"question": "upi pin", "source": "upi.md", "evidence": "upi pin", "expected": None},
    {"question": "zebra", "source": None, "evidence": None, "expected": None},
]


@pytest.fixture(autouse=True)
def clean_usage(monkeypatch):
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("LLM_MODEL_ID", raising=False)
    embeddings.reset_usage()
    generation.reset_llm_usage()


def row(answerable, rank=None, top_score=0.5):
    return {"answerable": answerable, "rank": rank, "top_score": top_score}


# --- the labelled questions ---

def test_every_answerable_question_has_a_matching_chunk():
    chunks = chunk_documents(load_directory())
    for item in load_questions():
        if item["source"]:
            assert any(is_relevant(chunk, item) for chunk in chunks), item["question"]


def test_expected_fact_is_in_the_right_chunk():
    chunks = chunk_documents(load_directory())
    for item in load_questions():
        if item["expected"]:
            right = [chunk for chunk in chunks if is_relevant(chunk, item)]
            assert any(has_expected(chunk["text"], item["expected"]) for chunk in right), item["question"]


def test_questions_are_unique_and_pass_the_input_guardrails():
    items = load_questions()
    assert len({item["question"] for item in items}) == len(items)
    for item in items:
        check = check_question(item["question"])
        assert check["allowed"], item["question"]
        assert check["question"] == item["question"]


# --- metrics ---

def test_recall_and_mrr_by_hand():
    rows = [row(True, 1), row(True, 2), row(True, 4), row(True, None), row(False)]
    assert recall_at_k(rows, 1) == 0.25
    assert recall_at_k(rows, 3) == 0.5
    assert recall_at_k(rows, 5) == 0.75
    assert mean_reciprocal_rank(rows) == pytest.approx((1 + 1 / 2 + 1 / 4) / 4)


def test_suggested_threshold_separates_the_two_groups():
    rows = [row(True, 1, 0.6), row(True, 1, 0.5), row(False, None, 0.1), row(False, None, 0.3)]
    best = suggest_threshold(rows)
    assert best["threshold"] == pytest.approx(0.4)
    assert best["kept"] == 1 and best["stopped"] == 1


def test_equally_good_thresholds_pick_the_lower_one():
    rows = [row(True, 1, 0.2), row(False, None, 0.1), row(False, None, 0.3), row(True, 1, 0.4)]
    assert suggest_threshold(rows)["threshold"] == pytest.approx(0.15)


def test_check_threshold_counts_both_mistakes():
    rows = [row(True, 1, 0.6), row(True, 1, 0.2), row(False, None, 0.1), row(False, None, 0.5)]
    check = check_threshold(rows, 0.3)
    assert check["kept"] == 0.5 and check["stopped"] == 0.5


def test_split_gives_both_halves_both_kinds():
    rows = [row(True, i) for i in range(1, 5)] + [row(False) for _ in range(4)]
    first, second = split_rows(rows)
    assert len(first) == len(second) == 4
    assert sum(r["answerable"] for r in first) == sum(r["answerable"] for r in second) == 2


@pytest.mark.parametrize("answer, expected, found", [
    ("Within 7 working days [1].", ["7", "seven"], True),
    ("Within a few days [7].", ["7"], False),          # only a citation number
    ("Within 17 days [1].", ["7"], False),             # part of another number
    ("Use graphsage [2].", ["GraphSAGE"], True),
])
def test_has_expected(answer, expected, found):
    assert has_expected(answer, expected) == found


# --- pipeline with the fake client ---

@pytest.mark.parametrize("mode", ["keyword", "semantic", "hybrid"])
def test_evaluate_search_finds_the_right_chunks(mode):
    client = KeywordBedrockClient()
    index = build_index(CHUNKS, client=client, cache_path=None)
    rows = evaluate_search(ITEMS, index, CHUNKS, client=client, cache_path=None, mode=mode)
    assert [r["rank"] for r in rows] == [1, 1, None]
    assert [r["answerable"] for r in rows] == [True, True, False]


def test_evaluate_answers_counts_answers_and_refusals(tmp_path):
    client = KeywordBedrockClient()
    index = build_index(CHUNKS, client=client, cache_path=None)
    rows = evaluate_answers(ITEMS, index, CHUNKS, client, embed_cache_path=None,
                            answer_cache_path=None, log_path=tmp_path / "log.jsonl")
    summary = summarize_answers(rows)
    assert summary["answered"] == (2, 2)
    assert summary["expected_fact"] == (1, 1)
    assert summary["refused"] == (1, 1)
    assert len(client.converse_requests) == 2          # 'zebra' was stopped before the LLM
