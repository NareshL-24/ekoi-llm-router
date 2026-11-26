"""
Sequential Model Scheduler & Request Queue.
Coordinates single-model GPU execution, concurrency for active models,
grouped queue scheduling, and idle auto-unloading.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config import settings
from models_catalog import get_model
from vllm_controller import vllm_controller
from sglang_controller import sglang_controller, get_gpu_memory_info

logger = logging.getLogger(__name__)


@dataclass
class QueuedRequest:
    model_id: str
    future: asyncio.Future
    enqueued_at: float = field(default_factory=time.time)
    priority: int = 0
    prompt_tokens: int = 1
    max_tokens: int = 256


class ParallelScheduler:
    """Admission-controlled, multi-worker scheduler with idle auto-unloading and LRU VRAM eviction."""

    def __init__(self):
        self._queue: List[QueuedRequest] = []
        self._lock = asyncio.Lock()
        self._active: Dict[str, int] = {}
        self._pinned: set[str] = set()
        self._last_used: Dict[str, float] = {}
        self._total_tokens: int = 0
        sglang_controller.set_on_worker_unloaded(self._handle_worker_unloaded)

    async def _handle_worker_unloaded(self, model_id: str) -> None:
        await self._pump_queue()

    @property
    def active_request_count(self) -> int:
        return sum(self._active.values())

    @property
    def queued_request_count(self) -> int:
        return len(self._queue)

    def select_model(self, task_type: str = "general", prompt_tokens: int = 0, max_tokens: int = 256) -> Optional[str]:
        registry = __import__("models_catalog", fromlist=["registry"]).registry
        candidates = [m for m in registry.get_all_entries() if m.enabled and m.type == "llm" and not m.pull]
        if not candidates:
            candidates = [m for m in registry.get_all_entries() if m.enabled and m.type == "llm"]
        if not candidates:
            return None

        task = (task_type or "general").lower()
        complex_task = any(k in task for k in ("code", "technical", "engineering", "reasoning", "complex", "architecture"))
        long_context = prompt_tokens + max_tokens > 12000

        scored = []
        for m in candidates:
            size = {"1B": 1, "3B": 3, "7B": 7, "8B": 8, "14B": 14}.get(m.size, 7)
            score = 0
            if sglang_controller.is_loaded(m.id):
                score += 500
            if m.id in self._pinned:
                score += 100
            quant = (m.quantization or "").upper()
            if "AWQ" in quant or "INT4" in quant:
                score += 30

            if long_context:
                score += 80 if size >= 14 else (50 if size >= 7 else 10)
            elif complex_task:
                score += 80 if size >= 14 else (50 if size >= 7 else 10)
            else:
                default = registry.get_default_model("llm")
                if default and m.id == default.id:
                    score += 100
                else:
                    score += 30 if size == 7 else (20 if size == 3 else -abs(size - 7) * 5)

            if m.path and not __import__("os").path.exists(m.path):
                score -= 1000
            scored.append((score, m.id))

        scored.sort(reverse=True)
        return scored[0][1]

    def estimate_prompt_tokens(self, body: dict) -> int:
        text_parts = []
        messages = body.get("messages", [])
        for msg in messages:
            content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
            if isinstance(content, str):
                text_parts.append(content)
        return max(1, sum(len(p) // 4 for p in text_parts))

    async def acquire_slot(self, requested_model_id: Optional[str] = None, prompt_tokens: int = 1, max_tokens: int = 256, task_type: str = "general", priority: int = 0, timeout: Optional[float] = None) -> str:
        model_id = requested_model_id
        if not model_id or model_id.lower() in ("auto", "automatic"):
            model_id = self.select_model(task_type, prompt_tokens, max_tokens)
        model = get_model(model_id)
        if not model or model.type != "llm":
            raise ValueError(f"Model '{model_id}' is not registered or is not an LLM")

        async with self._lock:
            if settings.MOCK_MODE:
                if not sglang_controller.is_loaded(model.id):
                    loaded = await sglang_controller.load(
                        model,
                        prompt_tokens,
                        max_tokens,
                        reserve_active=True,
                        pinned=model.id in self._pinned,
                    )
                    if not loaded:
                        raise RuntimeError(sglang_controller.last_errors.get(model.id, "Unable to load model"))
                else:
                    await sglang_controller.acquire_worker(model.id)
                self._active[model.id] = self._active.get(model.id, 0) + 1
                self._last_used[model.id] = time.time()
                return model.id

            if sglang_controller.is_loaded(model.id):
                if await sglang_controller.acquire_worker(model.id):
                    self._active[model.id] = self._active.get(model.id, 0) + 1
                    self._last_used[model.id] = time.time()
                    return model.id

            future = asyncio.get_running_loop().create_future()
            self._queue.append(QueuedRequest(
                model_id=model.id,
                future=future,
                priority=priority,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
            ))
            asyncio.create_task(self._pump_queue())

        try:
            await asyncio.wait_for(future, timeout or settings.QUEUE_TIMEOUT_SECONDS)
            return model.id
        except asyncio.TimeoutError:
            async with self._lock:
                if future in [q.future for q in self._queue]:
                    self._queue = [q for q in self._queue if q.future is not future]
            raise TimeoutError(f"Timed out waiting for model '{model.id}'")

    async def release_slot(self, model_id: str):
        async with self._lock:
            self._active[model_id] = max(0, self._active.get(model_id, 0) - 1)
            self._last_used[model_id] = time.time()
            remaining = self._active[model_id]
        await sglang_controller.release_worker(model_id, remaining)
        asyncio.create_task(self._pump_queue())

    async def _pump_queue(self):
        async with self._lock:
            q = None
            while self._queue:
                self._queue.sort(key=lambda item: (-item.priority, item.enqueued_at))
                candidate = self._queue.pop(0)
                if not candidate.future.done():
                    q = candidate
                    break
            if q is None:
                return
        model = get_model(q.model_id)
        if not model:
            if not q.future.done():
                q.future.set_exception(ValueError("Unknown model"))
            if self._queue:
                asyncio.create_task(self._pump_queue())
            return
        seq_before = sglang_controller.state_seq
        if sglang_controller.is_loaded(model.id):
            acquired = await sglang_controller.acquire_worker(model.id)
            if not acquired:
                async with self._lock:
                    if not q.future.done():
                        self._queue.insert(0, q)
                    has_more = bool(self._queue)
                if has_more and sglang_controller.state_seq != seq_before:
                    asyncio.create_task(self._pump_queue())
                return
        else:
            success = await sglang_controller.load(
                model,
                prompt_tokens=q.prompt_tokens,
                max_output_tokens=q.max_tokens,
                reserve_active=True,
                pinned=model.id in self._pinned,
            )
            if not success:
                error = sglang_controller.last_errors.get(model.id, "Failed to start SGLang worker")
                if "all resident workers are active or pinned" in error or "maximum concurrent model-loading operations" in error:
                    async with self._lock:
                        if not q.future.done():
                            self._queue.insert(0, q)
                        has_more = bool(self._queue)
                    if has_more and sglang_controller.state_seq != seq_before:
                        asyncio.create_task(self._pump_queue())
                    return
                if not q.future.done():
                    q.future.set_exception(RuntimeError(error))
                if self._queue:
                    asyncio.create_task(self._pump_queue())
                return
        async with self._lock:
            if q.future.done():
                worker = sglang_controller.workers.get(model.id)
                if worker:
                    await sglang_controller.release_worker(model.id, worker.active_requests - 1)
                if self._queue:
                    asyncio.create_task(self._pump_queue())
                return
            self._active[model.id] = self._active.get(model.id, 0) + 1
            self._last_used[model.id] = time.time()
        if not q.future.done():
            q.future.set_result(model.id)
        if self._queue:
            asyncio.create_task(self._pump_queue())

    async def pin(self, model_id: str):
        model = get_model(model_id)
        if not model:
            raise ValueError("Unknown model")
        self._pinned.add(model_id)
        await sglang_controller.set_pinned(model_id, True)

    async def unpin(self, model_id: str):
        self._pinned.discard(model_id)
        await sglang_controller.set_pinned(model_id, False)
        asyncio.create_task(self._pump_queue())

    async def unload(self, model_id: Optional[str] = None):
        if model_id:
            success = await sglang_controller.unload(model_id)
            if success:
                asyncio.create_task(self._pump_queue())
            return success
        for mid in list(sglang_controller.workers):
            if mid not in self._pinned:
                await sglang_controller.unload(mid)
        asyncio.create_task(self._pump_queue())
        return True

    async def pump_queue(self):
        await self._pump_queue()

    def get_status(self) -> dict:
        gpu = get_gpu_memory_info()
        workers = {}
        reserved = 0
        now = time.time()
        idle_timeout = settings.IDLE_UNLOAD_TIMEOUT
        for mid, w in sglang_controller.workers.items():
            reserved += sglang_controller.reserved_mb.get(mid, w.weight_mb)
            loaded = sglang_controller.is_loaded(mid)
            idle_seconds = round(max(0.0, now - w.last_used_at), 1) if w.active_requests == 0 else 0.0
            idle_unload_in = (
                max(0, int(idle_timeout - (now - w.last_used_at)))
                if idle_timeout > 0 and loaded and w.active_requests == 0 and not w.pinned
                else None
            )
            workers[mid] = {
                "loaded": loaded,
                "port": w.port,
                "active_requests": w.active_requests,
                "weight_mb": w.weight_mb,
                "kv_cache_mb": w.kv_mb,
                "pinned": w.pinned,
                "unloading": w.unloading,
                "last_used_at": w.last_used_at,
                "idle_seconds": idle_seconds,
                "idle_unload_in_seconds": idle_unload_in,
            }
        return {
            "mode": "parallel",
            "active_requests": self.active_request_count,
            "queued_requests": len(self._queue),
            "loaded_models": list(sglang_controller.workers),
            "reserved_mb": reserved,
            "pending_reserved_mb": sum(sglang_controller.pending_reserved_mb.values()),
            "loading_models": sorted(sglang_controller.loading),
            "workers": workers,
            "gpu": gpu,
            "queue_timeout_seconds": settings.QUEUE_TIMEOUT_SECONDS,
            "idle_unload_timeout_seconds": settings.IDLE_UNLOAD_TIMEOUT,
            "lru_unload_enabled": settings.LRU_UNLOAD_ENABLED,
            "recent_evictions": sglang_controller.evictions[-20:],
        }


# Global singleton instance
scheduler = ParallelScheduler()
