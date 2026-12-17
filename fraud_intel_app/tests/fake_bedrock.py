'''
A fake Bedrock client for the tests, so no test ever calls AWS or costs money.
- invoke_model (Titan embeddings): every word adds 1 to one position of the vector,
  so texts that share words get similar vectors.
- converse (LLM): returns a fixed answer and remembers every request.
  Model ids in `refuse_ids` are refused like Bedrock does when an inference profile is needed.
'''

import hashlib
import io
import json


# Looks like botocore's ClientError: the details are in error.response["Error"]
class FakeClientError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


PROFILE_NEEDED = ("Invocation of model ID amazon.nova-micro-v1:0 with on-demand throughput isn't "
                  "supported. Retry your request with the ID or ARN of an inference profile.")


class KeywordBedrockClient:
    def __init__(self, answer="Mules are recruited with fake job offers [1].", stop_reason="end_turn",
                 refuse_ids=(), error=None):
        self.calls = 0                  # embedding calls
        self.converse_requests = []     # LLM calls that succeeded
        self.refused = []               # LLM calls that were refused
        self.answer = answer
        self.stop_reason = stop_reason
        self.refuse_ids = refuse_ids
        self.error = error              # any other error to raise on converse

    def invoke_model(self, modelId, body, contentType, accept):
        self.calls += 1
        request = json.loads(body)
        vector = [0.0] * request["dimensions"]
        for word in request["inputText"].lower().split():
            position = int(hashlib.md5(word.encode()).hexdigest(), 16) % request["dimensions"]
            vector[position] += 1.0
        result = {"embedding": vector, "inputTextTokenCount": len(request["inputText"].split())}
        return {"body": io.BytesIO(json.dumps(result).encode())}

    def converse(self, modelId, system, messages, inferenceConfig):
        if self.error:
            raise self.error
        if modelId in self.refuse_ids:
            self.refused.append(modelId)
            raise FakeClientError("ValidationException", PROFILE_NEEDED)
        self.converse_requests.append({"modelId": modelId, "system": system,
                                       "messages": messages, "inferenceConfig": inferenceConfig})
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": self.answer}]}},
            "stopReason": self.stop_reason,
            "usage": {"inputTokens": 400, "outputTokens": 20, "totalTokens": 420},
        }


def make_chunk(i, source, text):
    return {"chunk_id": f"doc{i}-000", "doc_id": f"doc{i}", "chunk_index": 0, "text": text,
            "start_char": 0, "end_char": len(text), "source": source, "title": "Note",
            "date": None, "metadata": {}}


CHUNKS = [
    make_chunk(0, "mules.md", "money mule account receives stolen money recruited with fake job offers"),
    make_chunk(1, "upi.md", "upi pin is needed to send money"),
    make_chunk(2, "str.md", "suspicious transaction report filed with fiu"),
]
