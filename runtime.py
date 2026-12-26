"""Model-runtime optimisations with PyTorch + Hugging Face.
Usage: python runtime.py [all|baseline|kvcache|attention|dtype|threads|static|prefix|batch|lookup|assisted]"""
import copy, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from common import *

# Set the DEVICE environment variable to "cpu" to compare against the GPU.
DEVICE = os.getenv("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32   # fp32 models would crowd a 6 GB GPU
print("device:", DEVICE, DTYPE)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
kb = BM25(load("kb"))

def get_model(model_id=MODEL_ID, dtype=DTYPE, attn="sdpa", device=DEVICE):
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation=attn).to(device).eval()

def render(q, k=3):
    return tok.apply_chat_template(messages(q, kb.search(q, k)), tokenize=False, add_generation_prompt=True)

def encode(text):
    return tok(text, return_tensors="pt", add_special_tokens=False).to(DEVICE)

@torch.inference_mode()
def generate(model, q, k=3, **kw):
    x = encode(render(q, k)).to(model.device)
    args = dict(max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
    args.update(kw)
    out = model.generate(**x, **args)
    new = out[0, x.input_ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True), len(new)

def bench(name, model, n=8, **kw):
    rows = test_set(n)
    generate(model, rows[0]["q"], **kw)                    # warm-up, not measured
    lat, hits, toks = [], [], 0
    for r in rows:
        (ans, m), t = timed(lambda: generate(model, r["q"], **kw))
        lat.append(t); hits.append(correct(ans, r["answer"])); toks += m
    report(name, lat, hits, f"tok/s={toks / sum(lat):.1f}")

def baseline():
    bench("baseline + KV cache", get_model())

def kvcache():
    m = get_model()
    bench("KV cache OFF", m, n=4, use_cache=False)
    bench("KV cache ON", m, n=4, use_cache=True)

def attention():
    for a in ("eager", "sdpa"):
        bench(f"attention={a}", get_model(attn=a))

def dtype():
    for d in (torch.float32, torch.float16, torch.bfloat16) if DEVICE == "cuda" else (torch.float32, torch.bfloat16):
        bench(f"dtype={d}", get_model(dtype=d))

def threads():
    m = get_model(dtype=torch.float32, device="cpu")      # threads only matter on the CPU
    original = torch.get_num_threads()
    for n in sorted({1, 4, 6, 14, original}):
        torch.set_num_threads(n); bench(f"threads={n}", m, n=4)
    torch.set_num_threads(original)

def static():
    m = get_model()
    bench("dynamic cache, no compile", m)
    try:
        m.forward = torch.compile(m.forward, mode="reduce-overhead")
        bench("static cache + torch.compile", m, cache_implementation="static")
    except Exception as e:
        print("compile unavailable on this machine:", type(e).__name__, str(e)[:200])

def prefix():
    """Run the system prompt once, then reuse its KV cache for every request."""
    m = get_model()
    head = tok.apply_chat_template([{"role": "system", "content": SYSTEM}], tokenize=False)
    head_ids = encode(head)
    with torch.inference_mode():
        cache = m(**head_ids, past_key_values=DynamicCache(), use_cache=True).past_key_values
    print("cached prefix tokens:", head_ids.input_ids.shape[1])
    rows, lat0, lat1, h0, h1 = test_set(8), [], [], [], []
    generate(m, rows[0]["q"])
    for r in rows:
        assert render(r["q"]).startswith(head)
        (a, _), t = timed(lambda: generate(m, r["q"])); lat0.append(t); h0.append(correct(a, r["answer"]))
        (a, _), t = timed(lambda: generate(m, r["q"], past_key_values=copy.deepcopy(cache)))
        lat1.append(t); h1.append(correct(a, r["answer"]))
    report("no prefix cache", lat0, h0); report("prefix cache", lat1, h1)

@torch.inference_mode()
def batch():
    m, rows = get_model(), test_set(16)
    tok.padding_side = "left"                              # required for decoder-only batching
    for bs in (1, 4, 8, 16):
        total_new, total_t, hits = 0, 0.0, []
        for i in range(0, len(rows), bs):
            part = rows[i:i + bs]
            x = tok([render(r["q"]) for r in part], return_tensors="pt", padding=True,
                    add_special_tokens=False).to(DEVICE)
            out, t = timed(lambda: m.generate(**x, max_new_tokens=32, do_sample=False,
                                              pad_token_id=tok.eos_token_id))
            new = out[:, x.input_ids.shape[1]:]
            total_new += int((new != tok.eos_token_id).sum()); total_t += t
            hits += [correct(tok.decode(n, skip_special_tokens=True), r["answer"]) for n, r in zip(new, part)]
        print(f"batch={bs:<3} total={total_t:6.2f}s tok/s={total_new / total_t:6.1f} accuracy={sum(hits)}/{len(hits)}")

def lookup():
    m = get_model()
    bench("plain greedy", m)
    bench("prompt-lookup decoding", m, prompt_lookup_num_tokens=8)

def assisted():
    """Speculative decoding: a 0.5B draft proposes tokens, the 1.5B target verifies them."""
    target, draft = get_model("Qwen/Qwen2.5-1.5B-Instruct"), get_model()
    bench("1.5B alone", target)
    bench("1.5B + 0.5B draft", target, assistant_model=draft)

ALL = [baseline, kvcache, attention, dtype, threads, static, prefix, batch, lookup, assisted]
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    for f in ALL:
        if which in ("all", f.__name__):
            print(f"\n=== {f.__name__} ==="); f()
