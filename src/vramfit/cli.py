"""vramfit: will this LLM fit on my GPU?"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

from . import __version__, hardware, ollama
from .models import CATALOG, QUANTS, RUNTIME_OVERHEAD_GIB, Estimate, Model, estimate, find

VERDICT = {
    "gpu": ("fits on GPU", "32"),
    "partial": ("GPU + RAM", "33"),
    "cpu": ("CPU only", "33"),
    "no": ("won't fit", "31"),
}


def _color_enabled(stream) -> bool:
    if os.environ.get("NO_COLOR") or not stream.isatty():
        return False
    if os.name == "nt":
        os.system("")  # turns on ANSI escape handling in the Windows console
    return True


class Out:
    def __init__(self):
        self.color = _color_enabled(sys.stdout)

    def c(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def verdict(self, e: Estimate) -> str:
        label, code = VERDICT[e.verdict]
        if e.verdict == "partial":
            label = f"{label} ({e.gpu_share:.0%} GPU)"
        return self.c(label, code)


def _ctx(text: str) -> int:
    text = text.lower().strip()
    mult = 1024 if text.endswith("k") else 1
    return int(float(text.rstrip("k")) * mult)


def _hw_line(out: Out, hw: hardware.Hardware) -> str:
    if hw.gpus:
        gpus = ", ".join(f"{g.name} {g.vram_gib:.1f} GB" for g in hw.gpus)
    else:
        gpus = out.c("no GPU found (use --vram)", "33")
    return f"GPU: {gpus}   RAM: {hw.ram_gib:.1f} GB"


def _table(out: Out, rows: list[list[str]], header: list[str]) -> None:
    import re
    strip = re.compile(r"\033\[[0-9;]*m")
    widths = [max(len(strip.sub("", r[i])) for r in rows + [header]) for i in range(len(header))]

    def line(cells, bold=False):
        parts = []
        for i, cell in enumerate(cells):
            pad = widths[i] - len(strip.sub("", cell))
            parts.append(cell + " " * pad if i == 0 or i == len(cells) - 1 else " " * pad + cell)
        text = "  ".join(parts).rstrip()
        return out.c(text, "1") if bold else text

    print(line(header, bold=True))
    for r in rows:
        print(line(r))


def max_context(model: Model, quant: str, vram: float, headroom: float = 0.92) -> int:
    """Largest context (multiple of 1024) that keeps the whole model on the GPU, 0 if the weights alone don't fit."""
    free = vram * headroom - RUNTIME_OVERHEAD_GIB - model.weights_gib(quant)
    per_token = model.kv_cache_gib(1)
    if free <= 0 or per_token <= 0:
        return 0
    return min(int(free / per_token) // 1024 * 1024, model.max_ctx)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="vramfit",
        description="Will this LLM fit on my GPU? Checks popular open models, or the ones installed in Ollama, "
                    "against your VRAM and RAM.")
    p.add_argument("model", nargs="?", help="one model in detail, e.g. llama3.1:8b")
    p.add_argument("-q", "--quant", default="Q4_K_M", type=str.upper, choices=list(QUANTS),
                   help="quantization (default Q4_K_M)")
    p.add_argument("-c", "--ctx", default="8k", type=_ctx, help="context length, e.g. 4096, 32k (default 8k)")
    p.add_argument("--kv", default="f16", choices=["f16", "q8_0", "q4_0"], help="KV cache type (default f16)")
    p.add_argument("--ollama", action="store_true", help="check the models installed in Ollama instead")
    p.add_argument("--host", default=ollama.DEFAULT_HOST, help="Ollama address (default $OLLAMA_HOST or localhost)")
    p.add_argument("--vram", type=float, help="GPU memory in GB, overrides detection")
    p.add_argument("--ram", type=float, help="system RAM in GB, overrides detection")
    p.add_argument("--fits", action="store_true", help="only list models that run fully on the GPU")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("-V", "--version", action="version", version=f"vramfit {__version__}")
    args = p.parse_args(argv)

    out = Out()
    hw = hardware.detect()
    if args.vram is not None:
        hw.gpus = [hardware.Gpu("--vram", args.vram, "argument")]
    if args.ram is not None:
        hw.ram_gib = args.ram
    kv_bits = {"f16": 16, "q8_0": 8.5, "q4_0": 4.5}[args.kv]

    if args.ollama:
        try:
            models = ollama.installed(args.host)
        except OSError as e:
            print(f"vramfit: {e}", file=sys.stderr)
            return 2
        if not models:
            print("vramfit: no chat models installed in Ollama.", file=sys.stderr)
            return 1
    elif args.model:
        model = find(args.model)
        if model is None:
            names = ", ".join(m.name for m in CATALOG)
            print(f"vramfit: unknown model '{args.model}'. Known: {names}\n"
                  "Tip: --ollama reads any installed model.", file=sys.stderr)
            return 2
        return _detail(out, hw, model, args.ctx, kv_bits, args.json)
    else:
        models = CATALOG

    results = [estimate(m, m.quant if args.ollama and m.quant in QUANTS else args.quant,
                        args.ctx, hw.vram_gib, hw.ram_gib, kv_bits) for m in models]
    if args.fits:
        results = [r for r in results if r.verdict == "gpu"]

    if args.json:
        print(json.dumps({"hardware": {"gpus": [asdict(g) for g in hw.gpus], "vram_gib": hw.vram_gib,
                                       "ram_gib": hw.ram_gib, "unified": hw.unified},
                          "estimates": [asdict(r) for r in results]}, indent=2))
        return 0

    print(_hw_line(out, hw))
    print(out.c(f"context {args.ctx:,} tokens | KV cache {args.kv}"
                + ("" if args.ollama else f" | {args.quant}"), "2"))
    print()
    rows = [[r.model, r.quant, f"{r.weights_gib:.1f}", f"{r.kv_gib:.1f}", f"{r.total_gib:.1f} GB",
             out.verdict(r)] for r in results]
    if rows:
        _table(out, rows, ["model", "quant", "weights", "kv", "total", ""])
    else:
        print("Nothing fits fully on the GPU at this context. Try a smaller --ctx or --quant Q3_K_M.")
    return 0


def _detail(out: Out, hw, model: Model, ctx: int, kv_bits: float, as_json: bool) -> int:
    results = [estimate(model, q, ctx, hw.vram_gib, hw.ram_gib, kv_bits) for q in QUANTS]
    max_ctx = {q: max_context(model, q, hw.vram_gib) for q in QUANTS}
    if as_json:
        print(json.dumps({"model": asdict(model), "estimates": [asdict(r) for r in results],
                          "max_gpu_context": max_ctx}, indent=2))
        return 0

    print(_hw_line(out, hw))
    print(out.c(f"{model.name}: {model.params_b}B params, {model.layers} layers, "
                f"{model.kv_heads} KV heads x {model.head_dim} | context {min(ctx, model.max_ctx):,}", "2"))
    print()
    rows = [[r.quant, f"{r.weights_gib:.1f}", f"{r.kv_gib:.1f}", f"{r.total_gib:.1f} GB",
             f"{max_ctx[r.quant]:,}" if max_ctx[r.quant] else "-", out.verdict(r)] for r in results]
    _table(out, rows, ["quant", "weights", "kv", "total", "max ctx on GPU", ""])

    best = next((r for r in reversed(results) if r.verdict == "gpu"), None)
    print()
    if best:
        print(out.c(f"Best quality that fits fully on the GPU: {best.quant}", "32"))
    else:
        print(out.c("No quantization fits fully on the GPU at this context.", "33"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
