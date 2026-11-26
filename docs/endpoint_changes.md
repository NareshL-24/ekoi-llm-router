Ran diff API routes and main.py against main branch
Analyzed routes_embed.py:L1-87
Ran inspect unload and status endpoints on main branch
Ran check models_catalog.py differences from main

Comparing `main` (sequential vLLM) against `parallel` (parallel SGLang) shows that **chat, catalog, and embedding APIs remain compatible**, while **unload routes and `/health`'s `scheduler` sub-object have breaking changes** that could affect an existing platform built for `main`.

---

### 1. Breaking Changes vs. `main`

#### A. Unload Endpoint Path, Request Body & Response Changed ([api/routes_models.py](file:///home/ror-technologies/ekoi-llm-router/api/routes_models.py))

| Aspect | `main` branch | `parallel` branch | Impact on existing platform |
| :--- | :--- | :--- | :--- |
| **Routes** | `POST /api/models/unload`<br>`POST /unload` | `POST /models/unload` | Calls to `/api/models/unload` or `/unload` now return **`404 Not Found`**. |
| **Request body** | None required (unloads the single active model) | **Required JSON:** `{"model": "..."}` (or `"model_id"`) or `{"all": true}` | Empty body returns **`422 Unprocessable Entity`**. |
| **Response schema** | `{"status": "unloaded", "unloaded_model": "<id>", "gpu": {...}}` or `{"status": "no_active_model", "message": "...", "gpu": {...}}` | `{"status": "unloaded", "model": "<id> \| all_idle"}` (or `409` if pinned/active) | `unloaded_model`, `no_active_model`, and `gpu` keys are no longer returned. |

#### B. `GET /health` -> `scheduler` Sub-Object Schema Changed ([scheduler.py](file:///home/ror-technologies/ekoi-llm-router/scheduler.py))

The top-level shape of `GET /health` is still `{"status": "healthy", "scheduler": {...}, "gpu": {...}}`, and `gpu` is unchanged. However, inside `scheduler`, **`main`'s sequential keys were replaced** (only `active_requests` and `queued_requests` kept their names):

* **Removed from `scheduler`:**
  * `active_model` (`str | null`)
  * `is_vllm_running` (`bool`)
  * `is_switching` (`bool`)
  * `idle_timeout_seconds` (`int`)
  * `idle_timer_active` (`bool`)
  * `idle_seconds_remaining` (`int | null`)
* **Replaced in `parallel` with:**
  * `mode` (`"parallel"`)
  * `loaded_models` (`list[str]`)
  * `reserved_mb` (`int`), `pending_reserved_mb` (`int`)
  * `loading_models` (`list[str]`)
  * `workers` (`dict[model_id, {loaded, port, active_requests, weight_mb, kv_cache_mb, pinned, unloading, last_used_at, idle_seconds, idle_unload_in_seconds}]`)
  * `queue_timeout_seconds` (`float`), `idle_unload_timeout_seconds` (`int`), `lru_unload_enabled` (`bool`), `recent_evictions` (`list[dict]`)

---

### 2. Backwards-Compatible Behavioral Changes (Chat Routes)

In [api/routes_chat.py](file:///home/ror-technologies/ekoi-llm-router/api/routes_chat.py):
* **`POST /chat`, `POST /api/chat`, `POST /v1/chat/completions`:**
  * Existing Ollama and OpenAI request and response schemas (streaming and non-streaming) are **unchanged**.
  * **Additive inputs:** `model` now also accepts `"auto"` / `"automatic"` for automatic model selection, and `/v1/chat/completions` accepts an optional `"task_type"` string (default `"general"`), which is popped before forwarding to SGLang.
  * **Error code on queue/load failure:** `acquire_slot()` now catches `TimeoutError` (`QUEUE_TIMEOUT_SECONDS=300`) and `RuntimeError` (worker failure / `INSUFFICIENT_VRAM`) and returns **`503 Service Unavailable`** with `{"detail": "..."}` instead of an unhandled `500`.

---

### 3. New Endpoints Added in `parallel` (Non-Breaking)

All added in [api/routes_models.py](file:///home/ror-technologies/ekoi-llm-router/api/routes_models.py):
* `GET /models/loaded` — returns `{"models": [...], "workers": {...}}`
* `GET /gpu/status` — NVML telemetry plus `"reserved_mb"`
* `GET /scheduler/status` — full `ParallelScheduler.get_status()` payload
* `POST /models/load` — `{"model": "..."}` -> `{"status": "loaded", "model": "...", "evicted_models": [...]}` (`404` / `503` on failure)
* `POST /models/unload` — `{"model": "..."}` or `{"all": true}` -> `{"status": "unloaded", "model": "..."}` (`422` / `409` on failure)
* `POST /models/pin` & `POST /models/unpin` — `{"model": "..."}` -> `{"status": "pinned" | "unpinned", "model": "..."}`
* `GET /metrics` — Prometheus `text/plain; version=0.0.4` metrics

---

### 4. Unchanged Endpoints (100% Identical to `main`)

* `GET /api/models` & `GET /models` (`fields`, `type`, `include_disabled` query params and response schema)
* `GET /api/models/default` (`type`, `fields` query params and response schema)
* `GET /api/tags` (Ollama tags)
* `GET /v1/models` (OpenAI models list)
* `POST /api/embeddings` & `POST /v1/embeddings` ([api/routes_embed.py](file:///home/ror-technologies/ekoi-llm-router/api/routes_embed.py) is unmodified)

---

### Seamless Integration Option

If your existing platform calls `POST /api/models/unload` / `POST /unload` with an empty body or parses `GET /health` for `active_model`, `is_vllm_running`, `idle_timeout_seconds`, `idle_timer_active`, or `idle_seconds_remaining`, we can add backwards-compatibility route aliases and compatibility fields in `get_status()` so existing clients work without modification. Let me know if you'd like me to add those shims.