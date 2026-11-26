from __future__ import annotations

import asyncio
import os
import socket
import sys
import sysconfig
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set

import httpx

from config import settings
from models_catalog import ModelEntry, estimate_sglang_memory_fraction, resolve_sglang_command


@dataclass
class Worker:
    model_id: str
    port: int
    process: Optional[asyncio.subprocess.Process] = None
    loaded_at: Optional[float] = None
    weight_mb: int = 0
    kv_mb: int = 0
    active_requests: int = 0
    last_used_at: float = 0.0
    pinned: bool = False
    unloading: bool = False


def get_gpu_memory_info() -> dict:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        return {"available": True, "total_mb": round(m.total / 1048576, 1), "used_mb": round(m.used / 1048576, 1), "free_mb": round(m.free / 1048576, 1), "utilization_pct": u.gpu}
    except Exception:
        return {"available": False}


class SGLangController:
    def __init__(self):
        self.workers: Dict[str, Worker] = {}
        self.reserved_mb: Dict[str, int] = {}
        self.loading: set[str] = set()
        self._loading_lock = asyncio.Lock()
        self._admission_lock = asyncio.Lock()
        self.last_errors: Dict[str, str] = {}
        self.worker_logs: Dict[str, list[str]] = {}
        self.pending_reserved_mb: Dict[str, int] = {}
        self.evictions: list[dict] = []
        self.pinned_models: Set[str] = set()

    def is_loaded(self, model_id: str) -> bool:
        w = self.workers.get(model_id)
        return bool(
            w
            and model_id not in self.loading
            and not w.unloading
            and (settings.MOCK_MODE or (w.process and w.process.returncode is None))
        )

    def base_url(self, model_id: str) -> str:
        w = self.workers.get(model_id)
        port = w.port if w else settings.SGLANG_PORT_START
        return f"http://{settings.SGLANG_HOST}:{port}"

    def _available_port(self) -> int:
        port = settings.SGLANG_PORT_START
        while port < 65535:
            if port not in {w.port for w in self.workers.values()}:
                with socket.socket() as s:
                    s.settimeout(0.2)
                    if s.connect_ex((settings.SGLANG_HOST, port)) != 0:
                        return port
            port += 1
        raise RuntimeError("No SGLang worker ports available")

    def estimate_kv_mb(self, prompt_tokens: int, max_output_tokens: int) -> int:
        # Conservative 2-byte KV estimate plus model-independent overhead.
        return max(64, int((prompt_tokens + max_output_tokens) * 0.002))

    def available_resident_mb(self) -> int:
        gpu = get_gpu_memory_info()
        pending = sum(self.pending_reserved_mb.values())
        if not gpu.get("available"):
            return max(0, settings.GPU_MEMORY_BUDGET_MB - pending)
        budget_free = max(0, settings.GPU_MEMORY_BUDGET_MB - gpu["used_mb"] - pending)
        return min(gpu["free_mb"], budget_free)

    def estimate_worker_memory_mb(self, model: ModelEntry, prompt_tokens: int = 1, max_output_tokens: int = 256) -> int:
        gpu = get_gpu_memory_info()
        total_mb = gpu.get("total_mb", settings.GPU_MEMORY_BUDGET_MB)
        static_pool_mb = int(total_mb * estimate_sglang_memory_fraction(model))
        return static_pool_mb + self.estimate_kv_mb(prompt_tokens, max_output_tokens)

    def select_lru_victim(self, exclude: Optional[Set[str]] = None) -> Optional[str]:
        excluded = exclude or set()
        candidates = [
            worker
            for model_id, worker in self.workers.items()
            if model_id not in excluded
            and model_id not in self.loading
            and not worker.unloading
            and worker.active_requests == 0
            and not worker.pinned
            and self.is_loaded(model_id)
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda worker: worker.last_used_at).model_id

    async def load(
        self,
        model: ModelEntry,
        prompt_tokens: int = 1,
        max_output_tokens: int = 256,
        reserve_active: bool = False,
        pinned: bool = False,
    ) -> bool:
        async with self._admission_lock:
            if self.is_loaded(model.id):
                if pinned:
                    self.pinned_models.add(model.id)
                    self.workers[model.id].pinned = True
                if reserve_active and not await self._acquire_locked(model.id):
                    return False
                return True

            if len(self.loading) >= settings.MAX_LOADING_WORKERS:
                self.last_errors[model.id] = "maximum concurrent model-loading operations reached"
                return False

            estimate_mb = self.estimate_worker_memory_mb(model, prompt_tokens, max_output_tokens)
            excluded: Set[str] = {model.id}
            while estimate_mb > self.available_resident_mb():
                if not settings.LRU_UNLOAD_ENABLED:
                    self.last_errors[model.id] = (
                        f"INSUFFICIENT_VRAM: needs approximately {estimate_mb} MB; "
                        f"available {int(self.available_resident_mb())} MB and LRU unloading is disabled"
                    )
                    return False

                victim_id = self.select_lru_victim(exclude=excluded)
                if victim_id is None:
                    self.last_errors[model.id] = (
                        f"INSUFFICIENT_VRAM: needs approximately {estimate_mb} MB; "
                        f"available {int(self.available_resident_mb())} MB; all resident workers are active or pinned"
                    )
                    return False

                victim = self.workers[victim_id]
                before_free = self.available_resident_mb()
                if not await self._unload_locked(victim_id):
                    excluded.add(victim_id)
                    continue
                self.evictions.append({
                    "timestamp": time.time(),
                    "model_id": victim_id,
                    "last_used_at": victim.last_used_at,
                    "freed_mb": max(0, self.available_resident_mb() - before_free),
                    "requested_model_id": model.id,
                })

            async with self._loading_lock:
                self.loading.add(model.id)
            self.pending_reserved_mb[model.id] = estimate_mb
            self.last_errors.pop(model.id, None)
        try:
            if settings.MOCK_MODE:
                await asyncio.sleep(0.05)
                port = self._available_port()
                worker = Worker(model.id, port, loaded_at=time.time(), weight_mb=estimate_mb, last_used_at=time.time(), pinned=pinned or model.id in self.pinned_models)
                self.workers[model.id] = worker
                self.reserved_mb[model.id] = estimate_mb
                if reserve_active:
                    worker.active_requests = 1
                return True

            port = self._available_port()
            cmd = resolve_sglang_command(model, port)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            venv_bin = str(Path(sys.executable).resolve().parent)
            env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"
            ninja = Path(venv_bin) / "ninja"
            if ninja.exists():
                env["NINJA"] = str(ninja)
            purelib = Path(sysconfig.get_paths()["purelib"])
            cuda_root = purelib / "nvidia" / "cu13"
            cuda_bin = cuda_root / "bin"
            cuda_lib = cuda_root / "lib"
            nvcc = cuda_bin / "nvcc"
            if nvcc.exists():
                env["CUDA_HOME"] = str(cuda_root)
                env["CUDA_PATH"] = str(cuda_root)
                env["CUDACXX"] = str(nvcc)
                env["CUDA_NVCC_EXECUTABLE"] = str(nvcc)
                env["PATH"] = f"{venv_bin}{os.pathsep}{cuda_bin}{os.pathsep}{env.get('PATH', '')}"
                env["LD_LIBRARY_PATH"] = f"{cuda_lib}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}"
            gpu_before = get_gpu_memory_info()
            proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env)
            w = Worker(model.id, port, process=proc, loaded_at=time.time(), weight_mb=model.estimated_weight_mb(), last_used_at=time.time(), pinned=pinned or model.id in self.pinned_models)
            self.workers[model.id] = w
            self.worker_logs[model.id] = []
            asyncio.create_task(self._stream_worker_logs(model.id, proc))
            healthy = await self._wait_health(w)
            if not healthy:
                await proc.wait()
                self.workers.pop(model.id, None)
                recent = " ".join(self.worker_logs.get(model.id, [])[-8:])
                self.last_errors[model.id] = f"SGLang worker failed to become healthy: {w.model_id}. {recent}".strip()
                return False

            gpu_after = get_gpu_memory_info()
            if gpu_before.get("available") and gpu_after.get("available"):
                process_delta_mb = max(0, int(gpu_after["used_mb"] - gpu_before["used_mb"]))
                w.weight_mb = max(w.weight_mb, process_delta_mb)
            self.reserved_mb[model.id] = w.weight_mb
            if reserve_active:
                w.active_requests = 1
            return True
        except Exception as exc:
            self.last_errors[model.id] = str(exc)
            self.workers.pop(model.id, None)
            return False
        finally:
            self.pending_reserved_mb.pop(model.id, None)
            self.loading.discard(model.id)

    async def _acquire_locked(self, model_id: str) -> bool:
        worker = self.workers.get(model_id)
        if not worker or worker.unloading or not self.is_loaded(model_id):
            return False
        worker.active_requests += 1
        worker.last_used_at = time.time()
        return True

    async def acquire_worker(self, model_id: str) -> bool:
        async with self._admission_lock:
            return await self._acquire_locked(model_id)

    async def release_worker(self, model_id: str, active_requests: int) -> None:
        async with self._admission_lock:
            worker = self.workers.get(model_id)
            if worker:
                worker.active_requests = max(0, active_requests)
                worker.last_used_at = time.time()

    async def _stream_worker_logs(self, model_id: str, proc: asyncio.subprocess.Process) -> None:
        try:
            if proc.stdout is None:
                return
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    logs = self.worker_logs.setdefault(model_id, [])
                    logs.append(text)
                    if len(logs) > 50:
                        del logs[:-50]
        except asyncio.CancelledError:
            pass

    async def _wait_health(self, w: Worker) -> bool:
        deadline = time.time() + settings.SGLANG_STARTUP_TIMEOUT
        async with httpx.AsyncClient(timeout=2.0) as client:
            while time.time() < deadline:
                if w.process and w.process.returncode is not None:
                    return False
                try:
                    r = await client.get(f"http://{settings.SGLANG_HOST}:{w.port}/health")
                    if r.status_code == 200:
                        return True
                except Exception:
                    pass
                await asyncio.sleep(1)
        return False

    async def _unload_locked(self, model_id: str) -> bool:
        w = self.workers.get(model_id)
        if not w:
            return True
        if model_id in self.loading or w.active_requests or w.pinned or w.unloading:
            return False
        w.unloading = True
        try:
            if not settings.MOCK_MODE and w.process:
                w.process.terminate()
                try:
                    await asyncio.wait_for(w.process.wait(), timeout=10)
                except asyncio.TimeoutError:
                    w.process.kill()
                    await w.process.wait()
            self.workers.pop(model_id, None)
            self.reserved_mb.pop(model_id, None)
            return True
        except Exception as exc:
            w.unloading = False
            self.last_errors[model_id] = f"Failed to unload worker: {exc}"
            return False

    async def unload(self, model_id: str) -> bool:
        async with self._admission_lock:
            return await self._unload_locked(model_id)

    async def stop_all(self):
        async with self._admission_lock:
            for model_id in list(self.workers):
                worker = self.workers.get(model_id)
                if worker:
                    worker.pinned = False
                    worker.active_requests = 0
                await self._unload_locked(model_id)

    async def set_pinned(self, model_id: str, pinned: bool):
        async with self._admission_lock:
            if pinned:
                self.pinned_models.add(model_id)
            else:
                self.pinned_models.discard(model_id)
            w = self.workers.get(model_id)
            if w:
                w.pinned = pinned


sglang_controller = SGLangController()
