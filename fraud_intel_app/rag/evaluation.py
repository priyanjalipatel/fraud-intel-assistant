'''
This module handles Phase 6 (evaluation) of the RAG pipeline.
It measures how good the search and the answers are, using a small set of labelled questions
in data/eval/questions.jsonl, and suggests a value for MIN_SCORE from real scores.

Two kinds of questions:
    answerable    - the notes contain the answer. "source" is the right file and "evidence" is a
                    phrase that the right chunk must contain (chunk ids would change if we re-chunk).
    unanswerable  - the notes do NOT contain the answer ("source" is null). The right reply is
                    "I don't know". Some are off-topic, some are banking questions (harder).

What is measured:
    1. Recall@k   - for how many questions is the right chunk in the top k results
    2. MRR        - average of 1 / rank of the right chunk (1.0 = always first)
    3. MIN_SCORE  - the threshold that best separates answerable from unanswerable questions.
                    It is chosen on half of the questions and checked on the other half.
    4. Answers    - (only with --answers) does the LLM answer what it should and refuse the rest

Run: cd fraud_intel_app && uv run python -m rag.evaluation --estimate   (free, no AWS call)
     cd fraud_intel_app && uv run python -m rag.evaluation --keyword    (BM25 only, free, no AWS call)
     cd fraud_intel_app && uv run python -m rag.evaluation              (keyword vs semantic vs hybrid)
     cd fraud_intel_app && uv run python -m rag.evaluation --answers    (search + Nova Micro)
'''

import itertools
import json
import os
import re
import sys

from rag.embeddings import CACHE_FILE, estimate_cost
from rag.generation import TOP_K, answer_question
from rag.guardrails import GUARDRAIL_LOG_FILE, is_refusal
from rag.hybrid_search import best_score, hybrid_search, keyword_search
from rag.ingestion import INDEX_DIR, TRUNK_DIR
from rag.vector_store import search

# Set paths
QUESTIONS_FILE = os.path.join(TRUNK_DIR, 'data', 'eval', 'questions.jsonl')
RESULTS_FILE = os.path.join(INDEX_DIR, 'eval_results.json')

EVAL_TOP_K = 5                 # look at the top 5 chunks for every question


# 1. Load the labelled questions
def load_questions(path=QUESTIONS_FILE):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# 2. Is this chunk the right one for this question?
def is_relevant(chunk, item):
    return chunk["source"] == item["source"] and item["evidence"] in chunk["text"]


# 3. Search every question and note the rank of the right chunk (None = not found)
#    mode: "keyword" (BM25, free), "semantic" (Titan + FAISS) or "hybrid" (both, used for answers)
def evaluate_search(items, index, chunks, client=None, cache_path=CACHE_FILE, top_k=EVAL_TOP_K,
                    mode="hybrid"):
    rows = []
    for item in items:
        if mode == "keyword":
            results = keyword_search(item["question"], chunks, top_k=top_k)
        else:
            search_function = {"semantic": search, "hybrid": hybrid_search}[mode]
            results = search_function(item["question"], index, chunks, top_k=top_k, client=client,
                                      cache_path=cache_path)
        rank = None
        if item["source"]:
            for result in results:
                if is_relevant(result, item):
                    rank = result["rank"]
                    break
        rows.append({
            "question": item["question"],
            "answerable": item["source"] is not None,
            "rank": rank,
            # the cosine that is compared with MIN_SCORE (BM25 scores are on another scale)
            "top_score": None if mode == "keyword" else best_score(results[:TOP_K]),
            "top_source": results[0]["source"] if results else None,
        })
    return rows


# 4. Recall@k and MRR, only over the answerable questions
def recall_at_k(rows, k):
    ranks = [row["rank"] for row in rows if row["answerable"]]
    return sum(1 for rank in ranks if rank and rank <= k) / len(ranks)


def mean_reciprocal_rank(rows):
    ranks = [row["rank"] for row in rows if row["answerable"]]
    return sum(1 / rank for rank in ranks if rank) / len(ranks)


def print_search_report(mode, rows):
    recalls = ", ".join(f"Recall@{k} {recall_at_k(rows, k):.0%}" for k in [1, 3, 5])
    print(f"  {mode:<9} {recalls}, MRR {mean_reciprocal_rank(rows):.3f}")
    for row in rows:
        if row["answerable"] and (row["rank"] is None or row["rank"] > 3):
            print(f"            missed in top 3: {row['question']}  (top hit: {row['top_source']})")


# 5. Threshold: how many answerable questions pass, and how many unanswerable ones are stopped
def check_threshold(rows, threshold):
    good = [row["top_score"] for row in rows if row["answerable"]]
    bad = [row["top_score"] for row in rows if not row["answerable"]]
    kept = sum(1 for score in good if score >= threshold) / len(good)
    stopped = sum(1 for score in bad if score < threshold) / len(bad)
    return {"threshold": threshold, "kept": kept, "stopped": stopped,
            "balanced_accuracy": (kept + stopped) / 2}


# Try the middle point between every two neighbouring scores and keep the best one.
# If two are equally good, the lower one wins: the LLM can still say "I don't know",
# but a question stopped here never gets an answer.
def suggest_threshold(rows):
    scores = sorted({row["top_score"] for row in rows})
    candidates = [(a + b) / 2 for a, b in itertools.pairwise(scores)] or scores
    checks = [check_threshold(rows, threshold) for threshold in candidates]
    return max(checks, key=lambda check: (check["balanced_accuracy"], -check["threshold"]))


# Every second question of each kind goes to the other half, so both halves have both kinds
def split_rows(rows):
    good = [row for row in rows if row["answerable"]]
    bad = [row for row in rows if not row["answerable"]]
    return good[::2] + bad[::2], good[1::2] + bad[1::2]


# 6. Does the answer contain one of the expected words? (citations like [1] are removed first)
def has_expected(answer, expected):
    text = re.sub(r"\[\d+\]", " ", answer).lower()
    for word in expected:
        if re.search(rf"(?<!\w){re.escape(word.lower())}(?!\w)", text):
            return True
    return False


# 7. Full pipeline (with the LLM) for every question
def evaluate_answers(items, index, chunks, client=None, embed_cache_path=CACHE_FILE, **kwargs):
    rows = []
    for item in items:
        result = answer_question(item["question"], index, chunks, client,
                                 embed_cache_path=embed_cache_path, **kwargs)
        refused = is_refusal(result["answer"])
        correct = None                                  # None = no expected word to check
        if item["expected"]:
            correct = not refused and has_expected(result["answer"], item["expected"])
        rows.append({"question": item["question"], "answerable": item["source"] is not None,
                     "refused": refused, "correct": correct, "answer": result["answer"],
                     "guardrail": result["guardrail"]})
    return rows


def summarize_answers(rows):
    good = [row for row in rows if row["answerable"]]
    bad = [row for row in rows if not row["answerable"]]
    checked = [row for row in good if row["correct"] is not None]
    return {
        "answered": (sum(1 for row in good if not row["refused"]), len(good)),
        "expected_fact": (sum(1 for row in checked if row["correct"]), len(checked)),
        "refused": (sum(1 for row in bad if row["refused"]), len(bad)),
    }


def save_results(results, path=RESULTS_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


# Run this file directly: print the report and save every row to eval_results.json
if __name__ == "__main__":
    from rag.chunking import chunk_documents
    from rag.embeddings import get_bedrock_client, usage_summary
    from rag.generation import MIN_SCORE, llm_usage_summary
    from rag.ingestion import load_directory
    from rag.vector_store import load_index

    items = load_questions()

    if "--estimate" in sys.argv:
        tokens, dollars = estimate_cost([item["question"] for item in items])
        print(f"{len(items)} questions ≈ {tokens:,} Titan tokens ≈ ${dollars:.6f}. No AWS call made.")
        print(f"With --answers: at most {len(items)} Nova Micro calls ≈ ${len(items) * 0.00009:.4f}")
        sys.exit(0)

    # keyword search needs no AWS and no index
    if "--keyword" in sys.argv:
        print("SEARCH (keyword only, no AWS call made)")
        chunks = chunk_documents(load_directory())
        print_search_report("keyword", evaluate_search(items, None, chunks, mode="keyword"))
        sys.exit(0)

    index, chunks = load_index()          # build it first with: python -m rag.vector_store
    client = get_bedrock_client()
    results = {}
    print("SEARCH")
    for mode in ["keyword", "semantic", "hybrid"]:
        rows = evaluate_search(items, index, chunks, client, mode=mode)
        results[mode] = rows
        print_search_report(mode, rows)
    # from here on, rows = hybrid, the search that is used for the answers

    print("\nTOP SCORES")
    for answerable, label in [(True, "answerable"), (False, "unanswerable")]:
        scores = [row["top_score"] for row in rows if row["answerable"] == answerable]
        print(f"  {label:<13} min {min(scores):.3f}, avg {sum(scores) / len(scores):.3f}, "
              f"max {max(scores):.3f}")

    tune_rows, check_rows = split_rows(rows)
    best = suggest_threshold(tune_rows)
    print("\nMIN_SCORE")
    for label, check in [("now, all questions", check_threshold(rows, MIN_SCORE)),
                         ("suggested, tuning half", best),
                         ("suggested, other half", check_threshold(check_rows, best["threshold"]))]:
        print(f"  {label:<23} {check['threshold']:.3f}: keeps {check['kept']:.0%} of answerable, "
              f"stops {check['stopped']:.0%} of unanswerable")

    if "--answers" in sys.argv:
        answer_rows = evaluate_answers(items, index, chunks, client, log_path=GUARDRAIL_LOG_FILE)
        results["answers"] = answer_rows
        summary = summarize_answers(answer_rows)
        print("\nANSWERS")
        print("  answerable, got an answer:     {} of {}".format(*summary["answered"]))
        print("  expected fact in the answer:   {} of {}".format(*summary["expected_fact"]))
        print("  unanswerable, 'I don't know':  {} of {}".format(*summary["refused"]))

    save_results(results)
    print(f"\nEvery question saved to {RESULTS_FILE}")
    print(f"Embeddings: {usage_summary()}")
    print(f"LLM:        {llm_usage_summary()}")
