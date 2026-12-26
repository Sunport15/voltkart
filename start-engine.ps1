# Use the NVIDIA GPU
$env:LLAMA_ARG_DEVICE="Vulkan1"

# Q8_0 = quantised model, -ngl 99 = all layers on the GPU, -np 4 = four slots
llama-server -hf bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q8_0 --port 8089 -c 8192 -np 4 -ngl 99 --jinja