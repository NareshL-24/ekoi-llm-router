# SGLang Model Load & Unload Timing Log

**Hardware:** NVIDIA GeForce RTX 5090 (`32607.0 MB` VRAM)  
**Branch:** `parallel` (`ekoi-llm-router`)  
**Engine:** SGLang `0.5.23` (isolated `sglang.launch_server` process group per model, `MOCK_MODE=false`)  
**Date:** 2026-11-26

---

## Summary: Load vs. Unload Timing

| Operation | Observed Time | Notes |
| :--- | :--- | :--- |
| **Cold Load (`Qwen2.5-3B-Instruct_INT4_AWQ`)** | `20.56s` – `21.10s` | Subprocess spawn + weight load + KV pool alloc + health check (+ 32-tok chat in `20.56s`) |
| **Cold Load (`Qwen2.5-7B-Instruct_INT4_AWQ`)** | `21.13s` – `21.53s` | Coexisted in parallel alongside `3B` (`+7725.7 MB` VRAM) |
| **Cold Load (`Qwen2.5-14B-Instruct_INT4_AWQ`) + LRU Evict `3B`** | `22.89s` | Killed idle `3B`, reclaimed `6259.9 MB`, loaded `14B`, and completed 32-tok chat |
| **Immediate Unload (`POST /models/unload {"all": true}` for `7B` + `14B`)** | **`0.174s`** | Killed 2 SGLang process groups via `os.killpg(..., SIGKILL)`, freeing `~20.3 GB` VRAM |
| **Automatic Idle Timeout Unload (`IDLE_UNLOAD_TIMEOUT`)** | Triggered at **`20.0s`** (test) / **`300s`** (default) | Immediately kills idle worker process group once timeout elapses |

---

## Run 1: Preemptive LRU Eviction & Immediate Manual Unload (`IDLE_UNLOAD_TIMEOUT=300`)

Configuration: `IDLE_UNLOAD_TIMEOUT=300`, `LRU_UNLOAD_ENABLED=true`, `GPU_MEMORY_BUDGET_MB=30000`.

### Step-by-Step Execution Log

1. **Baseline**
   - GPU used: `1208.1 MB` | Free: `31398.9 MB` | Utilization: `9%`
2. **Request 1 — Chat on `Qwen2.5-3B-Instruct_INT4_AWQ`**
   - Total time (cold load + 32-token completion): **`20.56s`**
   - Reply: `"Hello, how can I help?"`
   - Loaded workers: `['Qwen2.5-3B-Instruct_INT4_AWQ']`
   - GPU used: `7456.4 MB` (`+6248.3 MB`)
   - `idle_unload_in_seconds`: `299`
3. **Request 2 — Chat on `Qwen2.5-7B-Instruct_INT4_AWQ` (`3B` sitting idle)**
   - Total time (cold load + 32-token completion): **`21.52s`**
   - Reply: `"2+2 is 4."`
   - Loaded workers: `['Qwen2.5-3B-Instruct_INT4_AWQ', 'Qwen2.5-7B-Instruct_INT4_AWQ']`
   - GPU used: `15182.1 MB` (`+7725.7 MB`)
   - `idle_unload_in_seconds`: `Qwen2.5-3B`: `278`, `Qwen2.5-7B`: `299`
4. **Request 3 — Chat on `Qwen2.5-14B-Instruct_INT4_AWQ` (triggers preemptive LRU eviction)**
   - Total time (kill `3B` + reclaim VRAM + cold load `14B` + 32-token completion): **`22.89s`**
   - Reply: `"Earth is one of the planets in our solar system."`
   - Eviction record:
     ```json
     {
       "timestamp": 1795692460.1690087,
       "model_id": "Qwen2.5-3B-Instruct_INT4_AWQ",
       "last_used_at": 1795692438.4170396,
       "freed_mb": 6259.9,
       "requested_model_id": "Qwen2.5-14B-Instruct_INT4_AWQ",
       "reason": "lru_eviction"
     }
     ```
   - Loaded workers: `['Qwen2.5-7B-Instruct_INT4_AWQ', 'Qwen2.5-14B-Instruct_INT4_AWQ']`
   - GPU used: `21469.8 MB`
   - OS check (`pgrep -af sglang.launch_server`): only `7B` (`port 30001`) and `14B` (`port 30000`) running.
5. **Request 4 — `POST /models/unload {"all": true}`**
   - Elapsed time to kill both `7B` and `14B`: **`0.174s`**
   - Response: `200 {"status": "unloaded", "model": "all_idle"}`
   - Loaded workers: `[]`
   - GPU used after `0.5s`: `1170.8 MB` (`-20299.0 MB` freed, back to baseline)
   - OS check (`pgrep -af sglang.launch_server`): `[]` (0 running processes)

---

## Run 2: Automatic Idle Timeout Unloading (`IDLE_UNLOAD_TIMEOUT=20`)

Configuration: `IDLE_UNLOAD_TIMEOUT=20` (shortened from `300s` for live observation), `LRU_UNLOAD_ENABLED=true`, `GPU_MEMORY_BUDGET_MB=30000`.

1. **Baseline:** GPU used `1233.6 MB` | Free `31373.4 MB`
2. **Chat 1 (`Qwen2.5-3B-Instruct_INT4_AWQ`):** `20.57s` -> GPU used `7483.5 MB`
3. **Chat 2 (`Qwen2.5-7B-Instruct_INT4_AWQ`):** `21.53s`
   - Because `7B` startup exceeded `20s`, `3B` hit its `20.0s` idle limit and auto-unloaded (`reason: "idle_timeout"`).
   - GPU used: `9017.8 MB`
4. **Chat 3 (`Qwen2.5-14B-Instruct_INT4_AWQ`):** `22.65s`
   - `7B` hit its `20.0s` idle limit while `14B` loaded and auto-unloaded (`reason: "idle_timeout"`).
   - GPU used: `13647.0 MB`
5. **After 25s idle:**
   - `14B` hit its `20.0s` idle limit (`reason: "idle_timeout"`, `idle_seconds: 20.0`).
   - Loaded workers: `[]`
   - GPU used: `1192.8 MB`
   - OS check (`pgrep -af sglang`): `[]` (0 running processes)

---

## Reference Pure-Load Timings (from `output/parallel_int4_benchmark_20261126T104431Z.log`)

Measured via `POST /models/load` (without inference):
- `Qwen2.5-3B-Instruct_INT4_AWQ`: `21.099s` (`reserved_mb: 6252`)
- `Qwen2.5-7B-Instruct_INT4_AWQ`: `21.127s`
- `meta-llama__Llama-3.2-1B-Instruct-AWQ`: `25.092s`
- `meta-llama__Llama-3.2-3B-Instruct-AWQ`: `26.103s`
- `Qwen2.5-14B-Instruct_INT4_AWQ` (including evicting `3B` + `7B`): `30.588s`
