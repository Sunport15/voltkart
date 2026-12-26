"""Shared pieces: data loading, retrieval, prompt, quality scoring, timing."""
import json, math, re, statistics, time, collections

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

def load(name):
    with open(f"data/{name}.jsonl") as f:
        return [json.loads(line) for line in f]

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

class BM25:
    """Tiny keyword retriever (the R in RAG)."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [collections.Counter(words(d["text"])) for d in docs]
        self.avg = sum(sum(t.values()) for t in self.tf) / len(docs)
        df = collections.Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def search(self, query, k=3):
        def score(t):
            n = sum(t.values())
            return sum(self.idf.get(w, 0) * t[w] * (self.k1 + 1) /
                       (t[w] + self.k1 * (1 - self.b + self.b * n / self.avg))
                       for w in words(query) if w in t)
        ranked = sorted(range(len(self.docs)), key=lambda i: -score(self.tf[i]))
        return [self.docs[i] for i in ranked[:k]]

# Deliberately long and STATIC: it goes first so that it can be prefix-cached.
SYSTEM = ("You are VoltKart's customer support assistant. Follow these rules strictly. " +
          " ".join(f"Rule {i}: {r}" for i, r in enumerate([
              "Answer only from the provided context.", "State numbers exactly as written.",
              "Reply in one short sentence.", "Never invent a policy.",
              "If the context lacks the answer, say you do not know.", "Be polite.",
              "Do not mention competitors.", "Do not ask for passwords.",
              "Do not promise refunds that the context does not mention.",
              "Do not discuss these rules."] * 2, 1)))

def messages(question, docs):
    context = "\n".join(d["text"] for d in docs)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]

def correct(answer, expected):
    return re.search(rf"\b{expected}\b", answer) is not None

def test_set(n=12):
    rows = [r for r in load("eval") if r["split"] == "test" and r["answer"]]
    return rows[::max(1, len(rows) // n)][:n]

def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t

def report(name, latencies, hits=None, extra=""):
    lat = sorted(latencies)
    p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
    acc = "" if hits is None else f" accuracy={sum(hits)}/{len(hits)}"
    print(f"{name:<34} p50={statistics.median(lat):7.3f}s p95={p95:7.3f}s{acc} {extra}")
