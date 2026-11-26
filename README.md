# ekoi-llm-router

VRAM-aware, multi-model SGLang inference gateway for local Safetensors checkpoints on NVIDIA GPUs.

## Architecture

- Independent SGLang worker process tree (`start_new_session=True`) per resident model
- Concurrent generation across different models
- Prompt/max-output KV-cache admission estimates
- Real NVML GPU memory and utilization monitoring
- Automatic task-based routing or explicit `model` selection
- Priority queues, configurable queue timeout, pinned workers
- **Automatic idle unloading (`IDLE_UNLOAD_TIMEOUT=300`):** Unpinned workers automatically unload after 5 minutes of inactivity once chat/inference completes
- **Immediate preemption & process-tree kill:** When another model is requested and VRAM is constrained (or on manual/idle unload), idle workers are immediately killed via `os.killpg(..., SIGKILL)` to terminate the SGLang launcher and child GPU processes and reclaim VRAM right away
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
- `GET /scheduler/status` (includes `idle_unload_timeout_seconds`, per-worker `idle_seconds` and `idle_unload_in_seconds`, and eviction `reason`: `idle_timeout` or `lru_eviction`)
- `POST /models/load {"model":"..."}`
- `POST /models/unload {"model":"..."}` (or `{"all": true}` to immediately kill all idle, unpinned workers)
- `POST /models/pin {"model":"..."}`
- `POST /models/unpin {"model":"..."}`
- `GET /metrics`

## Worker Lifecycle & Dynamic Unloading

Because each SGLang server instance hosts a single base model architecture in its own process tree, `ekoi-llm-router` manages dynamic unloading at the process level:

1. **Idle Auto-Unloading (`IDLE_UNLOAD_TIMEOUT=300`):** After a chat completion (or `/models/load`) finishes and `active_requests` drops to `0`, a per-worker countdown starts. If no new request arrives within `300` seconds (5 minutes), the worker is automatically unloaded. Set `IDLE_UNLOAD_TIMEOUT=0` to disable idle auto-unloading.
2. **Preemptive LRU Unloading (`LRU_UNLOAD_ENABLED=true`):** If another model is requested before the 5-minute idle window expires and free VRAM is insufficient for the new model's estimated reservation, the scheduler immediately evicts the least-recently-used idle, unpinned workers to free VRAM. Requests queue only when every resident worker is active or pinned.
3. **Immediate Process-Group Kill:** Unloading sends `SIGKILL` to the entire worker process group (`start_new_session=True` + `os.killpg`), immediately terminating the SGLang HTTP server, scheduler, detokenizer, and CUDA worker processes without leaving orphaned GPU memory consumers.

## Key environment variables

See `.env.example`. `GPU_MEMORY_BUDGET_MB` and `GPU_MEMORY_SAFETY_MB` constrain worker admission using NVML readings and the SGLang static-pool estimate. `MAX_LOADING_WORKERS` serializes cold loads. `IDLE_UNLOAD_TIMEOUT` (default `300` seconds) sets the maximum idle duration for unpinned workers after inference completes. `LRU_UNLOAD_ENABLED=true` (default) enables immediate eviction of idle workers when VRAM is needed for another model; set it to `false` to preserve current residents and reject/queue loads that cannot fit. Workers with active requests or pins are never evicted.

## Quantization compatibility

Quantization flags are catalog-declared and passed directly to SGLang. Safetensors checkpoints are never converted to GGUF. Unsupported checkpoint/backend combinations fail worker startup gracefully and remain visible through scheduler status and worker logs. NVML observes actual resident memory after startup; catalog estimates are used only for admission before the first load.
