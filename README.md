# vramfit

**Will this LLM fit on my GPU?** One command tells you, for popular open models or for everything installed in your Ollama, how much memory each needs and whether it runs fully on the GPU, split across GPU and RAM, or not at all.

```
$ vramfit
GPU: AMD Radeon RX 9070 XT 15.9 GB   RAM: 95.8 GB
context 8,192 tokens | KV cache f16 | Q4_K_M

model               quant  weights   kv    total
llama3.1:8b        Q4_K_M      4.5  1.0   6.1 GB  fits on GPU
qwen3:14b          Q4_K_M      8.4  1.2  10.2 GB  fits on GPU
gpt-oss:20b        Q4_K_M     11.8  0.4  12.8 GB  fits on GPU
gemma2:27b         Q4_K_M     15.4  2.9  18.8 GB  GPU + RAM (77% GPU)
qwen3:32b          Q4_K_M     18.5  2.0  21.1 GB  GPU + RAM (68% GPU)
llama3.3:70b       Q4_K_M     39.9  2.5  43.0 GB  GPU + RAM (33% GPU)
```

- **Zero dependencies.** Pure Python standard library; works on Windows, Linux and macOS.
- **Finds your hardware by itself:** NVIDIA (`nvidia-smi`), AMD and Intel on Windows (registry, correct above 4 GB unlike WMI), AMD on Linux (sysfs), Apple Silicon unified memory.
- **Counts the KV cache**, which is what actually blows up at long contexts, from each model's real layer and head layout.
- **Reads your Ollama library** (`--ollama`): real file sizes and architecture from `/api/show`, any model, not only the built-in list.
- **Answers "how long a context can I use?"** for each quantization.

## Install

```
pipx install git+https://github.com/furkiak/vramfit
```

or `pip install .` from a clone. Python 3.10+.

## Usage

```
vramfit                          # popular models at Q4_K_M, 8k context
vramfit -c 32k -q Q8_0           # another context and quantization
vramfit --fits                   # only what runs fully on the GPU
vramfit --ollama                 # the models you have installed
vramfit qwen2.5-coder:7b -c 32k  # one model: every quant, max context on GPU, best quality that fits
vramfit --vram 24 --ram 64       # plan for hardware you don't have yet
vramfit --kv q8_0                # quantized KV cache (OLLAMA_KV_CACHE_TYPE=q8_0)
vramfit --json                   # for scripts
```

```
$ vramfit qwen2.5-coder:7b -c 32k --vram 8
quant   weights   kv    total  max ctx on GPU
Q4_K_M      4.3  1.8   6.7 GB          32,768  fits on GPU
Q5_K_M      5.0  1.8   7.4 GB          31,744  GPU + RAM (99% GPU)
Q8_0        7.5  1.8   9.9 GB               -  GPU + RAM (73% GPU)

Best quality that fits fully on the GPU: Q4_K_M
```

## How the estimate works

```
total = weights + KV cache + runtime overhead
weights  = parameters x bits-per-weight of the quantization / 8
KV cache = 2 (K and V) x layers x KV heads x head dim x context x bytes per element
```

Bits per weight are the averages of llama.cpp's GGUF quantizations (Q4_K_M ~ 4.85). "Fits on GPU" leaves 8% headroom; the RAM side keeps 20% for the OS. The numbers are estimates: real usage moves a few hundred MB with the backend, batch size and flash attention. With `--ollama` the weights are the exact file sizes.

## Contributing

Missing a model? Add a line to `CATALOG` in [`src/vramfit/models.py`](src/vramfit/models.py) with its parameter count, layers, KV heads and head dimension from its `config.json`, and open a pull request.

## License

MIT
