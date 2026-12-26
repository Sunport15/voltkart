"""Application-level optimisations: often the biggest wins, and engine-independent.
Usage: python app_level.py [context|cache|distill]"""
import sys, numpy as np
from common import *

PRODUCTS = ["laptop", "phone", "headphones", "smartwatch", "camera", "monitor", "router", "speaker"]

def product_of(q):
    return next((p for p in PRODUCTS if p in words(q)), None)

class SemanticCache:
    """Exact match first, then embedding similarity, guarded by product name."""
    def __init__(self, threshold=0.88, guard=True):
        from sentence_transformers import SentenceTransformer
        self.enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.threshold, self.guard, self.exact, self.items = threshold, guard, {}, []

    def embed(self, q):
        return self.enc.encode(q, normalize_embeddings=True)

    def get(self, q):
        key = " ".join(words(q))
        if key in self.exact:
            return self.exact[key]
        v, p = self.embed(q), product_of(q)
        best = max(((float(v @ e), a) for e, ep, a in self.items if not self.guard or ep == p),
                   default=(0, None))
        return best[1] if best[0] >= self.threshold else None

    def put(self, q, answer):
        self.exact[" ".join(words(q))] = answer
        self.items.append((self.embed(q), product_of(q), answer))

def cache():
    """Replay 200 requests. A cached answer is the gold answer of the first asker,
    so a mismatch is a FALSE HIT. No LLM needed."""
    for guard in (False, True):
        for th in (0.80, 0.88, 0.95):
            c, hits, wrong = SemanticCache(th, guard), 0, 0
            for r in load("traffic"):
                gold = r["answer"] or "greet"
                got = c.get(r["q"])
                if got is None:
                    c.put(r["q"], (r["intent"], gold))
                else:
                    hits += 1; wrong += got != (r["intent"], gold)
            print(f"guard={guard!s:<5} threshold={th}: hit-rate={hits / 200:.0%} false-hits={wrong}")

def context():
    """Retrieve fewer chunks: less prefill work. Watch that the right chunk survives."""
    from runtime import get_model, generate, kb, render, tok
    m, rows = get_model(), test_set(12)
    for k in (8, 3, 1):
        lat, hits, ntok = [], [], []
        for r in rows:
            (a, _), t = timed(lambda: generate(m, r["q"], k=k))
            lat.append(t); hits.append(correct(a, r["answer"])); ntok.append(len(tok(render(r["q"], k)).input_ids))
        recall = sum(any(d["id"] == f"{r['intent']}-{r['product']}" for d in kb.search(r["q"], k)) for r in rows)
        report(f"top_k={k}", lat, hits, f"prompt_tokens={np.mean(ntok):.0f} recall={recall}/{len(rows)}")

def distill():
    """Distillation in miniature: the LLM (teacher) labels data, a tiny student learns it."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from runtime import get_model, tok, DEVICE
    import torch
    m, labels = get_model(), ["returns", "warranty", "shipping", "greeting"]

    def teacher(q):
        msgs = [{"role": "system", "content": f"Classify the message. Reply with one word from: {', '.join(labels)}."},
                {"role": "user", "content": q}]
        x = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            out = m.generate(**x, max_new_tokens=4, do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, x.input_ids.shape[1]:]).lower()
        return next((l for l in labels if l[:5] in text), "greeting")

    rows = load("eval")
    train, test = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "test"]
    student = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=10))
    student.fit([r["q"] for r in train], [teacher(r["q"]) for r in train])
    for name, fn in [("teacher (LLM)", teacher), ("student (TF-IDF+LR)", lambda q: student.predict([q])[0])]:
        lat, ok = [], []
        for r in test:
            y, t = timed(lambda: fn(r["q"])); lat.append(t); ok.append(y == r["intent"])
        report(name, lat, ok)

if __name__ == "__main__":
    {"context": context, "cache": cache, "distill": distill}[sys.argv[1] if len(sys.argv) > 1 else "cache"]()
