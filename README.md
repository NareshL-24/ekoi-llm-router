# ekoi-llm-router

VRAM-aware, multi-model SGLang inference gateway for local Safetensors checkpoints on NVIDIA GPUs.

## Architecture

- Independent SGLang worker process per resident model
- Concurrent generation across different models
- Prompt/max-output KV-cache admission estimates
- Real NVML GPU memory and utilization monitoring
- Automatic task-based routing or explicit `model` selection
- Priority queues, configurable queue timeout, pinned workers, optional LRU unloading
- OpenAI-compatible `/v1/chat/completions`, streaming included
- Ollama-compatible `/chat` and `/api/chat`

## Current catalog

`models.json` is the source of truth. It contains the locally available Qwen 2.5 3B/7B/14B and Llama 3/3.2 checkpoints, including FP16, AWQ, GPTQ, BNB, FP8, and SmoothQuant entries. Pull-only Hugging Face entries remain supported.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
MOCK_MODE=true python main.py
```

For GPU serving, install the NVIDIA driver/CUDA runtime and SGLang, then set `MOCK_MODE=false`.

```bash
pip install "sglang>=0.5.0"
nvidia-smi
python main.py
```

## Docker Compose

```bash
docker compose up --build -d
docker compose logs -f router
```

The Compose file uses NVIDIA device reservation and mounts the existing local checkpoint directories. Update those mounts if the catalog paths differ on your server.

## Routing

Explicit:

```bash
curl -X POST localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen2.5-7B-Instruct_INT4_AWQ","messages":[{"role":"user","content":"Explain KV caching"}],"stream":false}'
```

Automatic:

```bash
curl -X POST localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"auto","task_type":"complex technical reasoning","max_tokens":512,"messages":[{"role":"user","content":"Design a distributed scheduler"}]}'
```

## Operations

- `GET /models`
- `GET /models/loaded`
- `GET /gpu/status`
- `GET /scheduler/status`
- `POST /models/load {"model":"..."}`
- `POST /models/unload {"model":"..."}`
- `POST /models/pin {"model":"..."}`
- `POST /models/unpin {"model":"..."}`
- `GET /metrics`

## Key environment variables

See `.env.example`. `GPU_MEMORY_BUDGET_MB` and `GPU_MEMORY_SAFETY_MB` constrain worker admission using NVML readings and the SGLang static-pool estimate. `MAX_LOADING_WORKERS` serializes cold loads. With `LRU_UNLOAD_ENABLED=true` (default), admission unloads the least-recently-used idle, unpinned worker only when a new worker's estimated VRAM reservation does not fit. Requests queue when every possible victim is active or pinned. Set it to `false` to preserve current residents and reject/queue loads that cannot fit. Workers with active requests or pins are never evicted.

## Quantization compatibility

Quantization flags are catalog-declared and passed directly to SGLang. Safetensors checkpoints are never converted to GGUF. Unsupported checkpoint/backend combinations fail worker startup gracefully and remain visible through scheduler status and worker logs. NVML observes actual resident memory after startup; catalog estimates are used only for admission before the first load.
