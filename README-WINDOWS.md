# Windows setup (RTX 3050 6 GB), PowerShell

Update the NVIDIA driver first, then:

    winget install Python.Python.3.12
    winget install llama.cpp
    # open a new terminal, then in the voltkart folder:
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cu130
    pip install -r requirements.txt
    pip install accelerate bitsandbytes
    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
    python data.py

If activation is blocked: Set-ExecutionPolicy -Scope Process RemoteSigned

GPU versus CPU:

    python runtime.py baseline
    $env:DEVICE="cpu"; python runtime.py baseline; Remove-Item Env:DEVICE

Engine: run `llama-server --list-devices`. If both the Intel and NVIDIA GPUs appear,
select the NVIDIA one with its listed name, for example: $env:LLAMA_ARG_DEVICE="Vulkan0"

    python engine.py offload

Use curl.exe (not curl) to call the app.
