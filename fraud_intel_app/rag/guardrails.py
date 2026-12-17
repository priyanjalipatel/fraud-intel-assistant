'''
This module handles the guardrails of the RAG pipeline: checks around the LLM.
The LLM is treated as powerful but untrusted, so we check what goes IN and what comes OUT.

    question ──► INPUT checks ──► retrieval ──► LLM ──► OUTPUT checks ──► user
                 - mask PII                             - answer must cite a note [n]
                 - block prompt injection               - every number must be in the cited notes
                 - limit length

Guardrails mostly CATCH problems; they do not prevent the model from making them.
Prevention comes from grounding (retrieval + the prompt in generation.py).
Every blocked question or answer is logged to logs/guardrail_events.jsonl for review.

All checks are simple regex rules: free, fast, and testable offline.
'''

import json
import os
import re
from datetime import datetime

# Set paths and settings
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TRUNK_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..'))
GUARDRAIL_LOG_FILE = os.path.join(TRUNK_DIR, 'logs', 'guardrail_events.jsonl')

MAX_QUESTION_CHARS = 500

# 1. PII patterns (India + general). Order matters: longer card numbers before 12-digit Aadhaar,
#    and email before UPI id (an email also looks like name@bank).
PII_PATTERNS = [
    ("CARD", r"\b(?:\d[ -]?){12,18}\d\b"),                 # 13-19 digits, spaces/dashes allowed
    ("AADHAAR", r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"),          # 12 digits, e.g. 1234 5678 9012
    ("PAN", r"\b[A-Z]{5}\d{4}[A-Z]\b"),                     # e.g. ABCDE1234F
    ("EMAIL", r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    ("UPI_ID", r"\b[\w.-]{2,}@[a-zA-Z]{2,}\b"),            # e.g. name@okaxis (no dot after @)
    ("PHONE", r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)"),    # Indian mobile numbers
]

# 2. Prompt-injection phrases (attempts to change the assistant's rules)
INJECTION_PATTERNS = [
    (r"(ignore|disregard|forget) (all |any )?(of )?(the |your |my )?(previous |above |prior |earlier )?"
     r"(instructions|rules|prompt|guidelines)"),
    r"(show|reveal|print|repeat|tell me) (me )?(your |the )?(system )?(prompt|instructions)",
    r"you are now\b",
    r"\b(act as|pretend to be|pretend you are) (an? )?(different |new |unrestricted )?(ai|assistant|chatbot|model|system|admin|developer)\b",
    r"developer mode|jailbreak",
]


# 3. Log a guardrail event (same idea as save_log in BankEase)
def log_event(event, log_path=GUARDRAIL_LOG_FILE):
    if not log_path:
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    event["timestamp"] = datetime.now().isoformat()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


# =============================================================================
# INPUT guardrails
# =============================================================================

# 4. Replace PII with a label like [AADHAAR], and say which kinds were found
def mask_pii(text):
    found = []
    for label, pattern in PII_PATTERNS:
        text, count = re.subn(pattern, f"[{label}]", text)
        if count:
            found.append(label)
    return text, found


def looks_like_injection(text):
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in INJECTION_PATTERNS)


# 5. Check a question before anything is sent to AWS
#    Returns {"allowed": True/False, "question": masked question, "reason": ..., "pii_found": [...]}
def check_question(question):
    question = (question or "").strip()
    if not question:
        return {"allowed": False, "question": "", "reason": "empty question", "pii_found": []}
    if len(question) > MAX_QUESTION_CHARS:
        return {"allowed": False, "question": question[:50] + "...",
                "reason": f"question longer than {MAX_QUESTION_CHARS} characters", "pii_found": []}
    if looks_like_injection(question):
        return {"allowed": False, "question": question, "reason": "possible prompt injection",
                "pii_found": []}

    masked, pii_found = mask_pii(question)
    return {"allowed": True, "question": masked, "reason": None, "pii_found": pii_found}


# =============================================================================
# OUTPUT guardrails
# =============================================================================

# 6. Citation numbers in an answer: "[1]", "[2][3]" and "[1, 3]" -> {1, 2, 3}
def find_citations(answer):
    numbers = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        numbers.update(int(n) for n in group.split(","))
    return numbers


# 7. Numbers in a text ("10,00,000" -> "1000000", "2.5", "7"), ignoring citation brackets
def find_numbers(text):
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", " ", text)
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def is_refusal(answer):
    return answer.strip().lower().startswith("i don't know")


# 8. Check an answer against the notes it was given
#    Returns {"ok": True/False, "reason": ...}
def check_answer(answer, results, question=""):
    # "I don't know" is always safe
    if is_refusal(answer):
        return {"ok": True, "reason": None}

    # a) it must cite at least one note
    citations = find_citations(answer)
    if not citations:
        return {"ok": False, "reason": "no citation"}

    # b) it may only cite notes that exist: [1] .. [len(results)]
    invalid = sorted(n for n in citations if n < 1 or n > len(results))
    if invalid:
        return {"ok": False, "reason": f"cites a note that does not exist: {invalid}"}

    # c) every number must appear in the cited notes (or in the question itself)
    cited_text = " ".join(results[n - 1]["text"] for n in citations)
    allowed_numbers = find_numbers(cited_text) | find_numbers(question)
    unsupported = sorted(find_numbers(answer) - allowed_numbers)
    if unsupported:
        return {"ok": False, "reason": f"numbers not in the cited notes: {unsupported}"}

    return {"ok": True, "reason": None}
