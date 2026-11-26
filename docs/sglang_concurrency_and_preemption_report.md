# SGLang Live Experiment: Insufficient-VRAM Preemption & Concurrent Same-Model Chat Requests

**Hardware:** NVIDIA GeForce RTX 5090 (`32607.0 MB` VRAM)  
**Branch:** `parallel` (`ekoi-llm-router`)  
**Configuration:** `MOCK_MODE=false`, `IDLE_UNLOAD_TIMEOUT=300` (5 minutes), `LRU_UNLOAD_ENABLED=true`, `GPU_MEMORY_BUDGET_MB=30000`, `MAX_LOADING_WORKERS=1`  
**Date:** 2026-11-26

---

## Executive Answers

1. **If a model is sitting idle within the 5-minute window and VRAM is insufficient for another user's different model, does immediate unloading happen and is the new chat request served?**
   - **Yes.** When `User-D` requested `Qwen2.5-14B-Instruct_INT4_AWQ` while 3 other models sat idle (`252s`–`299s` remaining on their 5-minute idle timers), the router immediately killed the two oldest idle SGLang process trees (`Qwen2.5-3B` and `Qwen2.5-7B`) within **`0.20s`**, reclaimed **`14,048.8 MB`** of VRAM, loaded `14B`, and returned `User-D`'s chat completion in **`23.574s`** (`200 OK`).
2. **If a second user requests the *same* model simultaneously, can it be handled at once (or given to another worker)?**
   - **It is handled at once on the same model's worker via SGLang continuous batching—not via a duplicate second worker process.** Because `SGLangController.workers` maps `1` SGLang process per `model_id`, a second replica process is not spawned (avoiding duplicate 6–16 GB VRAM overhead). Instead, SGLang batches both users' requests in parallel on the GPU:
     - **Warm concurrent test (`14B`):** 2 users requesting `80` tokens each completed simultaneously in **`1.959s` wall-clock** (`1.959s` each, `peak_active_requests=2`) on 1 worker (`PID 1164192`).
     - **Cold-start concurrent race (`7B`):** 2 users hitting an unloaded model at the exact same instant resulted in **1** worker load (`PID 1164782`, `peak_queued_requests=1`), then concurrent execution (`peak_active_requests=2`), completing in **`22.149s` wall-clock** (`22.149s` and `22.089s`).

---

## Experiment 1: Hypothetical Insufficient VRAM While Idle Models Sit Inside the 5-Minute Window

### Initial Baseline
- GPU used: `1100.4 MB` | GPU free: `31506.6 MB` | Loaded models: `[]`

### Phase A: Three Users Chat with Three Different Models (All Remain Idle Within 5-Min Window)

| Step | User | Model | Elapsed | Tokens (Prompt / Completion) | GPU Used After | Idle Countdown Remaining |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `User-A` | `Qwen2.5-3B-Instruct_INT4_AWQ` | `20.761s` | `36` / `26` | `7363.7 MB` | `299s` |
| 2 | `User-B` | `Qwen2.5-7B-Instruct_INT4_AWQ` | `21.654s` | `37` / `22` | `15157.6 MB` | `3B: 278s`, `7B: 299s` |
| 3 | `User-C` | `meta-llama__Llama-3.2-3B-Instruct-AWQ` | `25.358s` | `42` / `18` | `20441.3 MB` | `3B: 252s`, `7B: 274s`, `Llama-3.2-3B: 299s` |

At the end of Step 3:
- `20441.3 MB` VRAM is in use (`12165.7 MB` physical free; `~9559 MB` left inside the `30000 MB` budget).
- All 3 workers are idle (`active_requests=0`) with `252s`–`299s` remaining before the 5-minute `IDLE_UNLOAD_TIMEOUT`.

### Phase B: `User-D` Suddenly Requests `Qwen2.5-14B-Instruct_INT4_AWQ` (`est_mb = 16303 MB`)

1. **Immediate Preemptive LRU Eviction (`reason: "lru_eviction"`):**
   - At `t = 1795692840.350`: `Qwen2.5-3B-Instruct_INT4_AWQ` (oldest idle, `last_used_at = 1795692793.093`) was killed -> **`6255.0 MB` freed**.
   - At `t = 1795692840.549` (`+0.199s`): `Qwen2.5-7B-Instruct_INT4_AWQ` (second oldest idle, `last_used_at = 1795692814.748`) was killed -> **`7793.8 MB` freed**.
   - Total VRAM freed across both kills: **`14048.8 MB`** in under `0.25s`.
   - `meta-llama__Llama-3.2-3B-Instruct-AWQ` (most recently used) remained resident (`PID 1163714`).
2. **New Request Fulfillment:**
   - `Qwen2.5-14B-Instruct_INT4_AWQ` loaded (`PID 1164192`) and completed `User-D`'s chat request (`200 OK`, `39` prompt / `42` completion tokens) in **`23.574s`** total.
   - Reply: *"GPU tensor cores are specialized processing units designed to accelerate matrix operations, which are fundamental in deep learning and artificial intelligence computations..."*
   - Final resident models: `['meta-llama__Llama-3.2-3B-Instruct-AWQ', 'Qwen2.5-14B-Instruct_INT4_AWQ']` (`20147.2 MB` GPU used).

---

## Experiment 2A: Two Concurrent Users Requesting the SAME Resident Model (`14B`)

Both `Concurrent-User-1` and `Concurrent-User-2` sent `/v1/chat/completions` (`max_tokens=80`) at the exact same instant to the already-loaded `Qwen2.5-14B-Instruct_INT4_AWQ` worker (`PID 1164192`).

| Metric | Observed Value |
| :--- | :--- |
| **Total Wall-Clock Time (both requests)** | **`1.959s`** |
| `Concurrent-User-1` latency (`80` completion tokens) | `1.959s` (`200 OK`) |
| `Concurrent-User-2` latency (`80` completion tokens) | `1.959s` (`200 OK`) |
| Peak `active_requests` observed | **`2`** |
| Resident SGLang processes | **1** worker for `14B` (`PID 1164192`), plus `Llama-3.2-3B` (`PID 1163714`) |
| Post-completion `active_requests` | `0` |

**Takeaway:** Both users finished in the exact same `1.959s` wall-clock time as a single request because SGLang's continuous batching processed both prompts in parallel inside the single `14B` worker.

---

## Experiment 2B: Two Concurrent Users Requesting the SAME Unloaded Model (`7B` Cold-Start Race)

All workers were unloaded first (`POST /models/unload {"all": true}` -> `0` loaded models, `1104.9 MB` GPU used). Then `Cold-User-1` and `Cold-User-2` simultaneously sent `/v1/chat/completions` (`max_tokens=64`) for `Qwen2.5-7B-Instruct_INT4_AWQ`.

| Metric | Observed Value |
| :--- | :--- |
| **Total Wall-Clock Time (load + both completions)** | **`22.149s`** |
| `Cold-User-1` latency (`58` completion tokens) | `22.149s` (`200 OK`) |
| `Cold-User-2` latency (`53` completion tokens) | `22.089s` (`200 OK`) |
| Peak `queued_requests` during load | **`1`** (second user queued while first triggered load) |
| Peak `active_requests` after load | **`2`** (both served concurrently once worker became healthy) |
| Resident SGLang processes spawned | **1** (`PID 1164782`, `Qwen2.5-7B-Instruct_INT4_AWQ`) |
| Post-completion `idle_unload_in_seconds` | `299s` (`active_requests=0`) |

**Takeaway:** On a cold-start race for the same unloaded model, the router deduplicates model loading (spawning only 1 SGLang worker instead of 2), queues the second request during startup, and dispatches both requests concurrently as soon as the worker is ready.

---

## Note on Multi-Worker Replicas for the Same Model

- **Current behavior:** One SGLang worker process per `model_id` (`Dict[str, Worker]`), relying on SGLang continuous batching for concurrent requests to the same model.
- **Spawning a second replica process for the same model:** Not currently implemented, and generally undesirable on a single 32 GB GPU because duplicating weights (e.g., `2 × 14B`) consumes twice the VRAM while competing for the same GPU SMs. On multi-GPU deployments where data-parallel replicas per model are desired, `SGLangController.workers` would need to be extended from `Dict[str, Worker]` to `Dict[str, List[Worker]]` with least-active dispatch and per-GPU device placement (`CUDA_VISIBLE_DEVICES`).
