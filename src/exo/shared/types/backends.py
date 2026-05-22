from enum import Enum


class Backend(str, Enum):
    MlxMetal = "MlxMetal"
    MlxCpu = "MlxCpu"
    MlxCuda = "MlxCuda"
    Vllm = "Vllm"
    # llama.cpp Vulkan backend — ARM Mali (RK3588 SBCs), AMD, Intel integrated
    Vulkan = "Vulkan"
    # llama.cpp Metal backend — Mac/Apple Silicon using GGUF instead of MLX
    # Allows Mac nodes to join cross-backend llama.cpp RPC clusters
    LlamaCppMetal = "LlamaCppMetal"
    # llama.cpp CUDA backend — NVIDIA GPUs using GGUF instead of MLX-CUDA
    # Allows CUDA desktops to join cross-backend llama.cpp RPC clusters
    LlamaCppCuda = "LlamaCppCuda"
