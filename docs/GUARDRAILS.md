# Guardrails and hallucination

**Written:** 2026-12-17 · **Code:** `fraud_intel_app/rag/guardrails.py`, used by `rag/generation.py`
· **Tests:** `tests/test_guardrails.py`, `tests/test_generation.py`

## 1. What guardrails are

Guardrails are **checks around the LLM**: on what goes in and what comes out, so the system only does
what it is allowed to do. The LLM is treated as a powerful but **untrusted** component.

```
question ──► INPUT guardrails ──► retrieval ──► LLM ──► OUTPUT guardrails ──► user
             mask PII                                   must cite a note [n]
             block prompt injection                     cited notes must exist
             limit length                               every number must be in the cited notes
```

They cover more than hallucination: privacy (PII), security (prompt injection), scope, format,
and grounding.

## 2. Do they prevent hallucination?

**Partly. Guardrails mainly *catch* hallucinations; they cannot stop the model from producing them.**

| Layer | Role | In this project |
|---|---|---|
| 1. **Prevention** | make hallucination less likely | FAISS top-3 retrieval, "answer ONLY from the notes", cite `[n]`, "I don't know" rule, `temperature 0`, `MIN_SCORE` gate (no LLM call without relevant context) |
| 2. **Detection** | catch it before the user sees it | output guardrails below |
| 3. **Containment** | limit the damage | replace the answer with "I don't know", log it |
| 4. **Measurement** | prove how often it still happens | Phase 6 evaluation (faithfulness) |

## 3. Input guardrails (before anything is sent to AWS)

| Check | Rule | On failure |
|---|---|---|
| **Empty / too long** | 1 to 500 characters | blocked, no AWS call (also protects credits) |
| **Prompt injection** | phrases like "ignore your previous instructions", "show me your system prompt", "you are now…", "pretend you are a different assistant", "developer mode" | blocked, no AWS call, logged |
| **PII masking** | Aadhaar (12 digits), card (13–19 digits), PAN (`ABCDE1234F`), Indian mobile, email, UPI id (`name@okaxis`) → `[AADHAAR]`, `[CARD]`, … | question **allowed**, but only the masked text is embedded, sent to Nova and logged |

- The masked question is used everywhere after the check, so **PII never reaches Bedrock**.
- `act as` alone is *not* blocked ("Why do students act as money mules?" is a normal question);
  only role changes like "act as an AI / assistant / admin" are.

## 4. Output guardrails (after the LLM, before the user)

| Check | Catches | On failure |
|---|---|---|
| **Has a citation** | an answer with no `[n]` (probably not from the notes) | answer → "I don't know", logged |
| **Citations exist** | `[7]` when only 3 notes were given | answer → "I don't know", logged |
| **Numbers are grounded** | any number (days, ₹ amounts, %, years) not in the *cited* notes or the question | answer → "I don't know", logged |
| "I don't know…" | always allowed (refusing is safe) | — |

- **Why numbers:** in a fraud tool, a made-up "30 days" deadline or "₹5 lakh" limit is the most
  harmful kind of hallucination, and it is cheap and reliable to catch.
- The number must be in the note that is **cited**: "7 days [3]" fails if 7 is only in note [1].
- Numbers are normalised: `10,00,000` → `1000000`.
- The cached raw answer is checked again on every use, so a changed rule applies to old answers too.

## 5. Logging

Every blocked question, blocked answer and PII masking is appended to
`fraud_intel_app/logs/guardrail_events.jsonl` (one JSON object per line, with a timestamp, like
BankEase's `save_log`). The folder is gitignored. Review it to find false positives and new attack
patterns. Tests write to a temp file instead.

## 6. What these checks do NOT catch

- **A wrong claim with a valid citation and no numbers**, e.g. "mules are mostly recruited via SMS [1]"
  when note [1] says "via job ads". That needs a **semantic** check:
  - **Amazon Bedrock Guardrails**, *contextual grounding check* (managed; scores whether the answer is
    supported by the source). Also offers content filters, denied topics and PII filters.
    **Charged by the amount of text checked**, so it is an optional later layer; check the price first.
  - Or an **LLM-as-judge**: a second model call that checks each sentence against the notes
    (costs one more call per answer; still not perfect).
- **Number words** ("seven days") are not checked, only digits.
- **Regex PII and injection rules** can miss new patterns or flag rare false positives; the log is how
  they get improved.

So: **hallucination can be reduced, detected and measured, but not fully eliminated.**

## 7. Interview line

> "I reduce hallucination mainly through grounding: good retrieval, a strict 'answer only from the
> context, cite sources, else say I don't know' prompt, temperature 0, and a similarity threshold so the
> LLM isn't called without relevant context. Guardrails are the second layer. They check the inputs and
> outputs, for example that every answer cites a retrieved source and that every number in it appears
> in the source, and they fall back to 'I don't know' when a check fails. Then I measure faithfulness
> in evaluation, because guardrails reduce hallucination but can't guarantee zero."

More interview answers: [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md).
