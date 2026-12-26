"""Model compression. Usage: python compress.py [int8|prune|bnb]"""
import io, sys, platform, torch
from torch.nn.utils import prune as P
from runtime import get_model, bench, MODEL_ID

def size_mb(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); return buf.tell() / 1e6

def int8():
    """Dynamic int8: weights stored as int8, activations quantised on the fly (CPU only)."""
    if platform.machine().lower() in ("arm64", "aarch64"):
        torch.backends.quantized.engine = "qnnpack"
    m = get_model(dtype=torch.float32, device="cpu")
    print(f"fp32 size {size_mb(m):.0f} MB"); bench("fp32", m)
    # torch.ao is deprecated in favour of torchao; it still shows the idea with no extra install.
    q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
    print(f"int8 size {size_mb(q):.0f} MB"); bench("int8 dynamic", q)

def prune():
    """Zeroing weights does NOT speed up dense kernels. Measure it and see."""
    m = get_model()
    bench("unpruned", m)
    for amount in (0.2, 0.3):                      # second step prunes 30% of what remains
        for mod in m.model.layers.modules():
            if isinstance(mod, torch.nn.Linear):
                P.l1_unstructured(mod, "weight", amount); P.remove(mod, "weight")
        bench(f"pruned (+{int(amount * 100)}% step)", m)

def bnb():
    """4-bit NF4. Needs an NVIDIA GPU and: pip install bitsandbytes accelerate"""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    m = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=cfg, device_map="cuda")
    bench("bitsandbytes 4-bit", m)

if __name__ == "__main__":
    {"int8": int8, "prune": prune, "bnb": bnb}[sys.argv[1] if len(sys.argv) > 1 else "int8"]()
