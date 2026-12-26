# VoltKart inference optimisation lab

Setup (Python 3.10-3.12, about 8 GB RAM; the 1.5B speculative tests need more free memory):

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python data.py

Engine (llama.cpp): `brew install llama.cpp` (macOS/Linux) or `winget install llama.cpp` (Windows).

Run order:

    python runtime.py baseline
    python runtime.py kvcache        # also: attention dtype threads static prefix batch lookup assisted
    python app_level.py cache        # also: context distill
    python compress.py int8          # also: prune, bnb (NVIDIA only)
    python engine.py quant           # also: prefix parallel kvquant spec grammar

Full app (two terminals; first download a model with `python engine.py quant`):

    llama-server -hf bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --port 8089 -c 8192 -np 4 --jinja
    uvicorn app:app --port 8000
    curl -N "http://127.0.0.1:8000/ask?q=How+long+is+the+laptop+warranty"
