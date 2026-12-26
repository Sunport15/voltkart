"""Benchmark an inference engine (llama.cpp's llama-server) under different settings.
Usage: python engine.py [offload|quant|prefix|parallel|kvquant|spec|grammar|all]"""
import json, os, shutil, subprocess, sys, time, requests
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download
from common import *

PORT = 8089
URL = f"http://127.0.0.1:{PORT}"
kb = BM25(load("kb"))

def gguf(quant="Q4_K_M", size="0.5B"):
    name = f"Qwen2.5-{size}-Instruct"
    return hf_hub_download(f"bartowski/{name}-GGUF", f"{name}-{quant}.gguf")

class Server:
    def __init__(self, model, *flags):
        exe = shutil.which("llama-server") or sys.exit("llama-server not found on PATH")
        self.cmd = [exe, "-m", model, "--port", str(PORT), "-c", "8192", "--jinja", *flags]
    def __enter__(self):
        self.log = open("llama-server.log", "w")
        self.p = subprocess.Popen(self.cmd, stdout=self.log, stderr=self.log)
        for _ in range(240):
            if self.p.poll() is not None:
                sys.exit("server exited; read llama-server.log")
            try:
                if requests.get(URL + "/health", timeout=1).ok:
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.5)
        self.__exit__(); sys.exit("server did not start")
    def __exit__(self, *a):
        self.p.terminate(); self.p.wait(); self.log.close()

def ask(q, cache_prompt=True, max_tokens=32, **extra):
    body = {"messages": messages(q, kb.search(q)), "stream": True, "temperature": 0,
            "max_tokens": max_tokens, "cache_prompt": cache_prompt, **extra}
    start, ttft, text, timings = time.perf_counter(), None, "", {}
    with requests.post(URL + "/v1/chat/completions", json=body, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            timings = d.get("timings", timings)
            piece = (d.get("choices") or [{}])[0].get("delta", {}).get("content")
            if piece:
                ttft = ttft or time.perf_counter() - start
                text += piece
    total = time.perf_counter() - start
    return {"text": text, "ttft": ttft or total, "total": total, "t": timings}

def bench(name, concurrency=1, **kw):
    rows = test_set(12)
    ask(rows[0]["q"], **kw)
    start = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        res = list(pool.map(lambda r: ask(r["q"], **kw), rows))
    wall = time.perf_counter() - start
    t = [x["t"] for x in res]
    ntok = sum(x.get("predicted_n", 0) for x in t)
    drafted, ok = sum(x.get("draft_n", 0) for x in t), sum(x.get("draft_n_accepted", 0) for x in t)
    extra = f"ttft={statistics.median(x['ttft'] for x in res):.3f}s throughput={ntok / wall:.1f}tok/s"
    if drafted:
        extra += f" draft-accept={ok / drafted:.0%}"
    report(name, [x["total"] for x in res], [correct(x["text"], r["answer"]) for x, r in zip(res, rows)], extra)

def offload():
    """Layers on the CPU only, half on the GPU, all on the GPU."""
    for n in ("0", "12", "99"):
        with Server(gguf(), "-np", "1", "-ngl", n):
            bench(f"gpu-layers={n}")

def quant():
    for q in ("f16", "Q8_0", "Q4_K_M"):
        path = gguf(q)
        with Server(path, "-np", "1"):
            bench(f"{q} ({os.path.getsize(path) / 1e6:.0f} MB)")

def prefix():
    with Server(gguf(), "-np", "1"):
        bench("cache_prompt=False", cache_prompt=False)
        bench("cache_prompt=True", cache_prompt=True)

def parallel():
    """Continuous batching: several slots decode together."""
    for slots in (1, 2, 4, 8):
        with Server(gguf(), "-np", str(slots)):
            bench(f"slots={slots}, 8 clients", concurrency=8)

def kvquant():
    for k in ("f16", "q8_0"):
        with Server(gguf(), "-np", "1", "-fa", "on", "-ctk", k, "-ctv", k):
            bench(f"KV cache {k}")

def spec():
    target, draft = gguf(size="1.5B"), gguf()
    configs = [("no speculation", []),
               ("draft model 0.5B", ["--spec-type", "draft-simple", "--spec-draft-model", draft,
                                     "--spec-draft-n-max", "8"]),
               ("n-gram (no draft model)", ["--spec-type", "ngram-simple", "--spec-draft-n-max", "16"])]
    for name, flags in configs:
        with Server(target, "-np", "1", *flags):
            bench(name)

def grammar():
    """Constrain output to valid labels: fewer tokens and nothing to parse or retry."""
    rule = 'root ::= "returns" | "warranty" | "shipping" | "greeting"'
    with Server(gguf(), "-np", "1"):
        for name, extra in [("free text", {"max_tokens": 32}), ("grammar", {"max_tokens": 4, "grammar": rule})]:
            lat = []
            for r in test_set(8):
                body = {"messages": [{"role": "user", "content": f"Classify as returns, warranty, shipping or greeting: {r['q']}"}],
                        "temperature": 0, **extra}
                res, t = timed(lambda: requests.post(URL + "/v1/chat/completions", json=body, timeout=120).json())
                lat.append(t)
            report(name, lat, extra=f"last={res['choices'][0]['message']['content'][:60]!r}")

ALL = [offload, quant, prefix, parallel, kvquant, spec, grammar]
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "quant"
    for f in ALL:
        if which in ("all", f.__name__):
            print(f"\n=== {f.__name__} ==="); f()
