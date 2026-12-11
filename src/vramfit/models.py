"""Model catalog, quantization table and the memory estimate."""
from __future__ import annotations

from dataclasses import dataclass

GIB = 1024 ** 3

# Average bits per weight of common GGUF quantizations (llama.cpp / Ollama), embeddings included.
QUANTS: dict[str, float] = {
    "Q2_K": 3.00,
    "Q3_K_M": 3.91,
    "Q4_0": 4.55,
    "Q4_K_M": 4.85,
    "Q5_K_M": 5.69,
    "Q6_K": 6.59,
    "Q8_0": 8.50,
    "F16": 16.00,
}

# Fixed cost on top of weights and KV cache: CUDA/ROCm/Metal context and compute buffers.
RUNTIME_OVERHEAD_GIB = 0.6


@dataclass(frozen=True)
class Model:
    name: str
    params_b: float      # billions of parameters
    layers: int
    kv_heads: int
    head_dim: int
    max_ctx: int = 131072
    weights_bytes: int | None = None  # exact file size when known (e.g. from Ollama)
    quant: str | None = None          # quantization of that file

    def weights_gib(self, quant: str) -> float:
        if self.weights_bytes and (self.quant is None or quant == self.quant):
            return self.weights_bytes / GIB
        return self.params_b * 1e9 * QUANTS[quant] / 8 / GIB

    def kv_cache_gib(self, ctx: int, kv_bits: float = 16) -> float:
        # K and V, per layer, per KV head, per position.
        return 2 * self.layers * self.kv_heads * self.head_dim * ctx * kv_bits / 8 / GIB


# Architecture numbers from the models' published configs. Sizes are approximate by nature.
CATALOG: list[Model] = [
    Model("llama3.2:1b", 1.24, 16, 8, 64),
    Model("llama3.2:3b", 3.21, 28, 8, 128),
    Model("phi3:3.8b", 3.82, 32, 32, 96, max_ctx=131072),
    Model("qwen2.5-coder:7b", 7.62, 28, 4, 128, max_ctx=32768),
    Model("mistral:7b", 7.25, 32, 8, 128, max_ctx=32768),
    Model("llama3.1:8b", 8.03, 32, 8, 128),
    Model("qwen3:8b", 8.19, 36, 8, 128, max_ctx=40960),
    Model("gemma2:9b", 9.24, 42, 8, 256, max_ctx=8192),
    Model("mistral-nemo:12b", 12.2, 40, 8, 128),
    Model("qwen2.5:14b", 14.8, 48, 8, 128, max_ctx=32768),
    Model("qwen3:14b", 14.8, 40, 8, 128, max_ctx=40960),
    Model("gpt-oss:20b", 20.9, 24, 8, 64),
    Model("gemma2:27b", 27.2, 46, 16, 128, max_ctx=8192),
    Model("qwen3:30b-a3b", 30.5, 48, 4, 128, max_ctx=40960),
    Model("qwen2.5-coder:32b", 32.8, 64, 8, 128, max_ctx=32768),
    Model("qwen3:32b", 32.8, 64, 8, 128, max_ctx=40960),
    Model("mixtral:8x7b", 46.7, 32, 8, 128, max_ctx=32768),
    Model("llama3.3:70b", 70.6, 80, 8, 128),
    Model("qwen2.5:72b", 72.7, 80, 8, 128, max_ctx=32768),
]


@dataclass(frozen=True)
class Estimate:
    model: str
    quant: str
    ctx: int
    weights_gib: float
    kv_gib: float
    total_gib: float
    verdict: str          # "gpu", "partial", "cpu", "no"
    gpu_share: float      # fraction of the model that fits in VRAM, 0..1


def estimate(model: Model, quant: str, ctx: int, vram_gib: float, ram_gib: float,
             kv_bits: float = 16, headroom: float = 0.92) -> Estimate:
    """How much memory the model needs at this context, and where it can run."""
    ctx = min(ctx, model.max_ctx)
    weights = model.weights_gib(quant)
    kv = model.kv_cache_gib(ctx, kv_bits)
    total = weights + kv + RUNTIME_OVERHEAD_GIB

    usable_vram = max(vram_gib * headroom - RUNTIME_OVERHEAD_GIB, 0.0)
    usable_ram = ram_gib * 0.80  # leave room for the OS and the editor

    if vram_gib > 0 and total <= vram_gib * headroom:
        verdict, share = "gpu", 1.0
    elif total <= usable_vram + usable_ram:
        share = min(usable_vram / (weights + kv), 1.0) if weights + kv else 0.0
        verdict = "partial" if share >= 0.05 else "cpu"
    else:
        verdict, share = "no", 0.0

    return Estimate(model.name, quant, ctx, weights, kv, total, verdict, share)


def find(name: str) -> Model | None:
    name = name.lower().removesuffix(":latest")
    for m in CATALOG:
        if m.name == name:
            return m
    matches = [m for m in CATALOG if m.name.startswith(name)]
    return matches[0] if len(matches) == 1 else None
