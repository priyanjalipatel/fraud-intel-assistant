'''
This module handles Phase 7 (API) of the RAG pipeline.
It puts the assistant behind a small web server, and serves a page with a microphone button.

    GET  /        the web page (api/static/index.html)
    GET  /health  is the server ready, and is it in demo mode
    POST /ask     {"question": "..."} -> answer + sources

Voice happens in the browser (Web Speech API), so this server only ever sees text:
    you speak -> browser makes text -> POST /ask -> answer -> browser reads it aloud

The server listens on 127.0.0.1 only: there is no login, so it must not be open to the network.

Run: cd fraud_intel_app && uv run python -m api.app --demo   (no AWS, $0, answers are copied sentences)
     cd fraud_intel_app && uv run python -m api.app          (real answers, needs Bedrock and the index)
Then open http://127.0.0.1:8000
'''

import os
import sys
import threading

import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse

from api.demo_client import get_demo_client
from rag.chunking import chunk_documents
from rag.embeddings import CACHE_FILE, get_bedrock_client
from rag.generation import ANSWER_CACHE_FILE, answer_question
from rag.ingestion import load_directory
from rag.vector_store import build_index, load_index

# Set paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PAGE_FILE = os.path.join(CURRENT_DIR, 'static', 'index.html')

app = FastAPI(title="Fraud Intelligence Assistant")

# What the server needs to answer questions (filled once at the start)
state = {"ready": False}

# One question at a time: the caches and the token budget are not safe to change in parallel
lock = threading.Lock()


# 1. Load everything before the first question
def setup(demo=False):
    if demo:
        # everything stays in memory: demo vectors must never reach the real caches
        client = get_demo_client()
        chunks = chunk_documents(load_directory())
        index = build_index(chunks, client=client, cache_path=None)
        state.update(embed_cache=None, answer_cache=None)
    else:
        client = get_bedrock_client()
        index, chunks = load_index()          # build it first with: python -m rag.vector_store
        state.update(embed_cache=CACHE_FILE, answer_cache=ANSWER_CACHE_FILE)
    state.update(client=client, index=index, chunks=chunks, demo=demo, ready=True)


# 2. The web page
@app.get("/")
def page():
    return FileResponse(PAGE_FILE)


@app.get("/health")
def health():
    return {"ready": state["ready"], "demo": state.get("demo", False)}


# 3. Answer one question (guardrails run inside answer_question)
@app.post("/ask")
def ask(question: str = Body(embed=True)):
    if not state["ready"]:
        raise HTTPException(503, "The assistant is still starting.")
    try:
        with lock:
            result = answer_question(question, state["index"], state["chunks"], state["client"],
                                     embed_cache_path=state["embed_cache"],
                                     answer_cache_path=state["answer_cache"])
    except Exception as e:
        # the details go to the terminal, not to the browser
        print(f"Error while answering: {type(e).__name__}: {e}")
        if "Budget exceeded" in str(e):
            raise HTTPException(429, "The token budget for this run is used up. Restart the server "
                                     "to continue.") from e
        raise HTTPException(503, "The assistant could not answer right now. Please try again.") from e
    result["demo"] = state["demo"]
    return result


# Run this file directly to start the server
if __name__ == "__main__":
    setup(demo="--demo" in sys.argv)
    print("Demo mode: no AWS, answers are copied sentences" if state["demo"] else "Using Amazon Bedrock")
    uvicorn.run(app, host="127.0.0.1", port=8000)
