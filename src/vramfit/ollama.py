"""Reads the models installed in a local Ollama server, with their real file sizes and architecture."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .models import Model, find

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def _host(host: str) -> str:
    host = host.rstrip("/")
    return host if host.startswith(("http://", "https://")) else "http://" + host


def _call(host: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(_host(host) + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.load(resp)


def _arch(info: dict) -> tuple[int, int, int] | None:
    """block_count, head_count_kv, head dim from /api/show model_info."""
    arch = info.get("general.architecture")
    if not arch:
        return None

    def get(key):
        return info.get(f"{arch}.{key}")

    layers = get("block_count")
    heads = get("attention.head_count")
    kv_heads = get("attention.head_count_kv") or heads
    if isinstance(kv_heads, list):  # per-layer lists in some architectures
        kv_heads = max(kv_heads)
    head_dim = get("attention.key_length")
    if not head_dim and heads and get("embedding_length"):
        head_dim = get("embedding_length") // (max(heads) if isinstance(heads, list) else heads)
    if layers and kv_heads and head_dim:
        return int(layers), int(kv_heads), int(head_dim)
    return None


def installed(host: str = DEFAULT_HOST) -> list[Model]:
    """Raises OSError when Ollama is not reachable."""
    try:
        tags = _call(host, "/api/tags")
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise OSError(f"Ollama is not reachable at {_host(host)} ({e})") from e

    models = []
    for entry in tags.get("models", []):
        name = entry.get("name", "?")
        details = entry.get("details", {})
        quant = (details.get("quantization_level") or "").upper() or None
        size = entry.get("size")
        arch = None
        max_ctx = 131072
        try:
            show = _call(host, "/api/show", {"model": name})
            info = show.get("model_info", {})
            arch = _arch(info)
            a = info.get("general.architecture")
            max_ctx = int(info.get(f"{a}.context_length") or max_ctx)
        except (urllib.error.URLError, TimeoutError, ValueError, TypeError):
            pass

        known = find(name)
        if arch is None and known is not None:
            arch = (known.layers, known.kv_heads, known.head_dim)
        if arch is None:
            continue  # embedding models and the like: nothing to estimate

        params = _params_b(details.get("parameter_size")) or (known.params_b if known else 0.0)
        models.append(Model(name, params, *arch, max_ctx=max_ctx, weights_bytes=size, quant=quant))
    return models


def _params_b(text: str | None) -> float | None:
    if not text:
        return None
    text = text.strip().upper()
    try:
        if text.endswith("B"):
            return float(text[:-1])
        if text.endswith("M"):
            return float(text[:-1]) / 1000
    except ValueError:
        pass
    return None
