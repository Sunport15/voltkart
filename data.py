"""Generate the VoltKart synthetic dataset: knowledge base, eval set, traffic log."""
import json, random, pathlib

random.seed(42)
OUT = pathlib.Path("data"); OUT.mkdir(exist_ok=True)
PRODUCTS = ["laptop", "phone", "headphones", "smartwatch", "camera", "monitor", "router", "speaker"]
TOPICS = {
    "returns":  ("return window", "days", [7, 10, 14, 15, 21, 30, 45, 60],
                 ["How many days do I have to return a {p}?",
                  "What is the return window for the {p}?",
                  "Can I send back my {p}? How long do I have?"]),
    "warranty": ("warranty period", "months", [6, 9, 12, 18, 24, 30, 36, 48],
                 ["How long is the {p} warranty?",
                  "What is the warranty period for a {p}?",
                  "For how many months is my {p} covered?"]),
    "shipping": ("standard delivery time", "business days", [2, 3, 4, 5, 6, 8, 9, 11],
                 ["How long does delivery of a {p} take?",
                  "When will my {p} arrive?",
                  "What is the shipping time for the {p}?"]),
}
kb, evalset = [], []
for topic, (label, unit, values, questions) in TOPICS.items():
    vals = random.sample(values, len(values))
    for p, v in zip(PRODUCTS, vals):
        kb.append({"id": f"{topic}-{p}", "product": p, "topic": topic,
                   "text": f"VoltKart {p} policy. The {label} for a {p} is {v} {unit}. "
                           f"Keep the invoice and order number. Contact support for exceptions."})
        for i, q in enumerate(questions):
            evalset.append({"q": q.format(p=p), "intent": topic, "product": p,
                            "answer": str(v), "split": "train" if i < 2 else "test"})
for g in ["hi", "hello there", "thanks", "thank you so much", "good morning", "bye"]:
    for split in ("train", "test"):
        evalset.append({"q": g, "intent": "greeting", "product": None, "answer": None, "split": split})

# Real support traffic is skewed: a few questions repeat a lot (that is why caching works).
weights = [1 / (i + 1) for i in range(len(evalset))]
order = random.sample(evalset, len(evalset))
traffic = random.choices(order, weights=weights, k=200)

for name, rows in [("kb", kb), ("eval", evalset), ("traffic", traffic)]:
    (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"data/{name}.jsonl: {len(rows)} rows")
