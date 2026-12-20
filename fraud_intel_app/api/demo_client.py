'''
This module handles the demo mode of the API: a stand-in for Amazon Bedrock that costs $0
and needs no AWS account. It lets us try the page and the voice while Bedrock is not available.

It is NOT an AI model:
    invoke_model - makes a vector by counting words, so search only matches the same words (no meaning)
    converse     - copies the best matching sentence from the notes and cites it, like [1]

Never use its results for the evaluation (Phase 6), and never save its vectors in the real cache.
'''

import hashlib
import io
import json
import re
from types import SimpleNamespace

DEMO_MODEL_ID = "demo (no AI model)"

# Common words say nothing about the topic, so they are not counted
STOP_WORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "before", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "i", "if", "in", "is", "it", "its", "may", "me", "must", "my",
    "not", "of", "on", "or", "should", "so", "than", "that", "the", "their", "them", "then",
    "there", "they", "this", "to", "was", "we", "what", "when", "where", "which", "who", "why",
    "will", "with", "you", "your",
}


# 1. Text -> list of useful words ("accounts" and "account" count as the same word)
def get_words(text):
    words = re.findall(r"\w+", text.lower())
    return [word.rstrip("s") for word in words if word not in STOP_WORDS]


# 2. Same input and output format as Titan
def demo_invoke_model(modelId, body, contentType, accept):
    request = json.loads(body)
    vector = [0.0] * request["dimensions"]
    words = get_words(request["inputText"])
    for word in words:
        position = int(hashlib.md5(word.encode()).hexdigest(), 16) % request["dimensions"]
        vector[position] += 1.0
    result = {"embedding": vector, "inputTextTokenCount": len(words)}
    return {"body": io.BytesIO(json.dumps(result).encode())}


# 3. Same input and output format as Nova Micro (Converse API)
def demo_converse(modelId, system, messages, inferenceConfig):
    message = messages[0]["content"][0]["text"]
    notes, question = message.rsplit("\n\nQuestion: ", 1)
    question_words = set(get_words(question))

    # the sentence that shares the most words with the question (short lines are headings, skip them)
    best, best_score = "I don't know. The notes do not cover this question.", 0
    parts = re.split(r"\[(\d+)\] \(source: [^)]*\)\n", notes)      # ["Notes:", "1", text, "2", text, ...]
    for n, text in zip(parts[1::2], parts[2::2]):
        for sentence in re.split(r"\n+|(?<=[.!?])\s+", text):
            score = len(question_words & set(get_words(sentence)))
            if len(sentence) >= 40 and score > best_score:
                best, best_score = f"{sentence.strip(' -')} [{n}]", score

    return {
        "output": {"message": {"role": "assistant", "content": [{"text": best}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0},
    }


def get_demo_client():
    return SimpleNamespace(invoke_model=demo_invoke_model, converse=demo_converse)
