"""The optimised end-to-end app: cache -> route -> retrieve -> engine (streaming).
Start the engine first (see README), then: uvicorn app:app --port 8000"""
import json, requests
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from app_level import SemanticCache, product_of
from common import BM25, load, messages, words

ENGINE = "http://127.0.0.1:8089/v1/chat/completions"
app, kb, cache = FastAPI(), BM25(load("kb")), SemanticCache()
GREETINGS = {"hi", "hello", "hello there", "thanks", "thank you so much", "good morning", "bye"}

@app.get("/ask")
def ask(q: str):
    def reply(text, source):
        return StreamingResponse(iter([text]), media_type="text/plain", headers={"X-Source": source})
    if " ".join(words(q)) in GREETINGS:                       # route: no model needed
        return reply("Hello! How can I help with your VoltKart order?", "rule")
    if (hit := cache.get(q)) is not None:
        return reply(hit, "cache")
    if product_of(q) is None:                                 # ask instead of guessing
        return reply("Which product is this about?", "rule")

    def stream():
        body = {"messages": messages(q, kb.search(q, 3)), "stream": True, "temperature": 0,
                "max_tokens": 48, "cache_prompt": True}
        answer, finished = "", False
        with requests.post(ENGINE, json=body, stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line == b"data: [DONE]":
                    finished = True
                elif line.startswith(b"data: "):
                    choices = json.loads(line[6:]).get("choices") or [{}]
                    piece = choices[0].get("delta", {}).get("content") or ""
                    answer += piece
                    yield piece
        if finished and answer:                               # never cache a cut-off reply
            cache.put(q, answer)
    return StreamingResponse(stream(), media_type="text/plain", headers={"X-Source": "model"})
