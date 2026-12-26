# VoltKart inference optimisation: results and observations

A record of the experiments run on this project, what they showed, and what to do next.

## Setup

- Dell G15 5530, Windows, Intel i7-13650HX (6 performance + 8 efficiency cores), 16 GB RAM
- NVIDIA RTX 3050 Laptop GPU (6 GB), plus Intel integrated graphics
- PyTorch experiments: transformers + PyTorch with CUDA
- Engine experiments: llama.cpp `llama-server`, build 13718, using Vulkan
- Models: Qwen2.5-0.5B-Instruct (1.5B as the main model for speculative decoding)

## Summary

| Technique | Result here | Verdict |
| --- | --- | --- |
| GPU instead of CPU (PyTorch) | about 4x faster than a 6-thread CPU | Big win |
| Selecting the NVIDIA GPU (llama.cpp) | 3.5x to 8.5x more throughput | Big win |
| Batching (PyTorch) | up to 4.8x more tokens/s | Big win for throughput |
| Parallel slots (llama.cpp) | best at 2 to 4 slots | Useful with several users |
| CPU thread tuning | about 2x faster than default | Big win on CPU |
| KV cache | about 1.6x faster | Keep on |
| Quantisation | smaller files, more tokens/s | Useful, check accuracy |
| Prefix caching | little or no gain | Keep on, matters for long prompts |
| Speculative decoding | no gain, draft model slower | Leave off |

## How to read the numbers

- **p50:** typical time for a whole answer. **p95:** the slow end.
- **ttft:** time until the first word.
- **tok/s:** tokens generated per second.
- **accuracy:** answers containing the correct number.

Test sets are small (4 to 16 questions) and most experiments ran once, so treat small differences as noise. Do not compare PyTorch and llama.cpp timings directly: weights and test setups differ.

## PyTorch results

### GPU and CPU baseline (8 questions)

| Run | p50 | p95 | Accuracy | tok/s |
| --- | --- | --- | --- | --- |
| GPU, float16 | 0.289 s | 0.482 s | 7/8 | 43.0 |
| CPU, float32, default threads | 2.332 s | 2.979 s | 7/8 | 5.4 |
| CPU, float32, 6 threads | 1.215 s | 1.709 s | 7/8 | 9.9 |

Tune the baseline before judging an optimisation: the GPU looked 8x faster until the CPU was set to 6 threads.

### KV cache, GPU (4 questions)

| Setting | p50 | p95 | Accuracy | tok/s |
| --- | --- | --- | --- | --- |
| Off | 0.524 s | 0.622 s | 3/4 | 30.6 |
| On | 0.327 s | 0.398 s | 3/4 | 48.2 |

The cache avoids reprocessing earlier tokens for every new token.

### CPU threads (4 questions)

| Threads | p50 | p95 | Accuracy | tok/s |
| --- | --- | --- | --- | --- |
| 1 | 3.656 s | 4.026 s | 3/4 | 3.9 |
| 4 | 1.509 s | 1.673 s | 3/4 | 9.8 |
| 6 | 1.303 s | 1.505 s | 3/4 | 11.2 |
| 14 | 1.460 s | 1.635 s | 3/4 | 10.2 |

Six threads (the number of performance cores) was best. More threads did not help.

### Prefix caching, GPU (8 questions, 247-token prefix)

| Setting | p50 | p95 | Accuracy |
| --- | --- | --- | --- |
| Off | 0.292 s | 0.472 s | 7/8 |
| On | 0.272 s | 0.456 s | 7/8 |

The system prompt's keys and values are computed once and reused. It must be at the start of the prompt.

### Batching, GPU (16 questions)

| Batch size | Total time | tok/s | Accuracy |
| --- | --- | --- | --- |
| 1 | 4.27 s | 38.4 | 15/16 |
| 4 | 1.56 s | 105.3 | 15/16 |
| 8 | 0.97 s | 169.3 | 15/16 |
| 16 | 0.89 s | 186.3 | 15/16 |

One pass over the weights serves several answers. Past 8, throughput rises little while each request waits longer.

## llama.cpp results

### Which GPU is used (12 questions, 8 clients, Q4_K_M)

`Vulkan0` is the Intel graphics and `Vulkan1` is the RTX 3050.

| Slots | p50, no device chosen | p50, Vulkan1 | tok/s, no device chosen | tok/s, Vulkan1 |
| --- | --- | --- | --- | --- |
| 1 | 5.100 s | 0.578 s | 25.2 | 135.7 |
| 2 | 3.789 s | 0.465 s | 26.3 | 173.8 |
| 4 | 1.760 s | 0.541 s | 42.6 | 150.8 |
| 8 | 8.151 s | 0.656 s | 17.4 | 147.6 |

The first run probably used the Intel GPU, fully or partly. This was not confirmed from the log.

With `Vulkan1`, ttft was 0.535, 0.387, 0.338 and 0.455 s for 1, 2, 4 and 8 slots. Accuracy was 11/12 in every run.

### Quantisation

| Version | Size | p50 | p95 | ttft | tok/s | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| f16 | 994 MB | 0.072 s | 0.196 s | 0.031 s | 90.0 | 12/12 |
| Q8_0 | 531 MB | 0.073 s | 0.167 s | 0.042 s | 99.2 | 12/12 |
| Q4_K_M | 398 MB | 0.108 s | 0.149 s | 0.048 s | 117.6 | 11/12 |

Fewer bits mean less data to read per token. Q8_0 is the choice for this app.

### Speculative decoding (1.5B main model)

| Setup | p50 | p95 | ttft | tok/s | Guesses accepted | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| None | 0.103 s | 0.283 s | 0.062 s | 75.5 | none made | 12/12 |
| 0.5B draft model | 0.250 s | 0.436 s | 0.075 s | 41.8 | 41% | 12/12 |
| n-gram | 0.104 s | 0.282 s | 0.057 s | 80.2 | 36% | 12/12 |

Guessing and checking cost more than they saved: answers are short, many guesses were rejected, and the draft model is not much smaller than the main one.

### Prefix caching (Q4_K_M)

| cache_prompt | p50 | p95 | ttft | tok/s | Accuracy |
| --- | --- | --- | --- | --- | --- |
| False | 0.113 s | 0.174 s | 0.054 s | 103.4 | 11/12 |
| True | 0.120 s | 0.175 s | 0.055 s | 105.4 | 11/12 |

No measurable difference: the prompt is too short for it to matter.

## Full app

The app runs rules, then cache, then retrieval, then the engine. A laptop warranty question returned the correct answer (9 months) with `x-source: model`.

Watch for false cache hits: a warranty answer must not be returned for a returns question about the same product.

## Chosen configuration

Saved as `start-engine.ps1`:

```powershell
$env:LLAMA_ARG_DEVICE="Vulkan1"
llama-server -hf bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q8_0 --port 8089 -c 8192 -np 4 -ngl 99 --jinja
```

Prefix caching is set in `app.py` (`"cache_prompt": True`). Speculative decoding is off. The slot count was measured with Q4_K_M, so re-check it with Q8_0.

## Theory behind each script

**The basics.** A model answers in two phases. *Prefill* reads the whole prompt in parallel. *Decode* writes one token at a time, reading the weights for each step, so it is usually limited by memory speed. Every optimisation below skips work, shrinks it, or shares it.

### data.py: the dataset
Creates policy articles, test questions with known answers, and 200 requests where a few questions repeat often. Known answers let every speed-up be checked for accuracy, and repetition gives caching something to do.

### common.py: shared parts
- **Retrieval (BM25, RAG):** ranks articles by shared words, weighting rare words more. Only the best few go into the prompt, so the model need not memorise policies.
- **Prompt order:** fixed instructions come first and changing text last, so the start can be cached.
- **Measurement:** records latency and checks for the expected number.

### runtime.py: how the model is run (PyTorch)
- **baseline:** greedy decoding (always the most likely token) with the KV cache on. The reference point.
- **kvcache:** stores each earlier token's keys and values instead of recomputing them at every step. Costs memory.
- **attention:** `eager` computes attention as separate steps; `sdpa` uses one fused, optimised kernel for the same maths.
- **dtype:** float16 and bfloat16 use half the memory of float32. Speed depends on hardware support.
- **threads:** splits CPU work across cores. Threads wait for each other, so slower efficiency cores can cancel the benefit of more threads.
- **static:** a fixed-size KV cache keeps tensor shapes constant, so `torch.compile` can build optimised code. The first call is slow, and compiling may not work on every Windows setup.
- **prefix:** computes the system prompt's KV cache once and copies it for each request.
- **batch:** runs several prompts in one forward pass, sharing each read of the weights. Raises throughput, can raise waiting time. Prompts are padded on the left to line up.
- **lookup:** guesses the next tokens by copying from the prompt, then verifies them in one pass.
- **assisted:** speculative decoding. A small draft model guesses; the larger model verifies. Pays off only if enough guesses are accepted.

### compress.py: making the model smaller
- **int8:** stores linear-layer weights in 8 bits and quantises activations as it runs. CPU experiment.
- **bnb:** stores weights in 4 bits (NF4) on the GPU and computes in float16. Saves memory; speed may not improve.
- **prune:** sets the smallest weights to zero. Dense kernels still multiply the zeros, so speed should barely change and accuracy can fall.

### app_level.py: avoiding model work
- **context:** fewer retrieved articles mean a shorter prefill, but the right one may be missed. With this data, the top 1 finds it for 64 of 72 questions and the top 3 for all 72.
- **cache:** an exact cache matches the same words. A semantic cache compares *embeddings* (lists of numbers representing meaning). A lower threshold gives more hits and more wrong ones; requiring the same product reduces mistakes.
- **distill:** the large model (teacher) labels questions and a tiny classifier (student) learns from them. Much cheaper for a narrow task, but only as good as the labels.

### engine.py: settings of an inference engine
- **offload:** chooses how many layers run on the GPU.
- **quant:** compares weights stored in 16, about 8 and about 4 bits.
- **prefix:** reuses the cached part of a prompt between requests.
- **parallel:** continuous batching. New requests join as others finish, up to the number of slots.
- **kvquant:** stores the KV cache itself in 8 bits, which matters for long contexts and many users.
- **spec:** speculative decoding with a draft model, or with n-grams (repeated runs of tokens).
- **grammar:** only allows output that fits a rule, such as four valid labels, so there is nothing to parse or retry.

### app.py: the whole pipeline
Cheapest step first: a rule for greetings, the answer cache, a clarifying question if no product is named, retrieval, then the engine. Streaming shows words as they arrive, which lowers the wait felt by the user rather than the total time. Only completed answers are cached.

### start-engine.ps1: fixed settings
Saves the chosen GPU, model and flags so every run uses the same setup.

## Problems met and fixes

| Problem | Fix |
| --- | --- |
| `source .venv/bin/activate` is for macOS/Linux | `.\.venv\Scripts\Activate.ps1` |
| `Torch not compiled with CUDA enabled` | Reinstall torch from the `cu130` index |
| `llama-server` not found | Install llama.cpp, then open a new terminal |
| `can't open file` or `Could not import module "app"` | Run commands from the `voltkart` folder |
| Very slow engine results | Set `LLAMA_ARG_DEVICE="Vulkan1"` |
| `curl` rejects `-N` in PowerShell | Use `curl.exe` |
| `URL rejected: Bad query` | Replace spaces with `+` |
| `Not Found` at the root address | Expected: use `/ask?q=...` |

## Still to try (no results recorded)

- `python runtime.py attention`, `dtype`, `static`, `lookup`, `assisted`
- `python compress.py bnb`, `int8`, `prune`
- `python app_level.py cache`, `context`, `distill`
- `python engine.py offload`, `kvquant`, `grammar`
- The repeated question in the full app, to confirm `x-source: cache`
