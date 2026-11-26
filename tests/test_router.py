"""
Unit tests for ekoi-llm-router models.json catalog, field projection, and command generation.
Runs without GPU or vLLM dependency.
"""

import asyncio
import os
import signal
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
import unittest

# Ensure router directory is on path
router_root = Path(__file__).resolve().parent.parent
if str(router_root) not in sys.path:
    sys.path.insert(0, str(router_root))

os.environ["MOCK_MODE"] = "true"

from models_catalog import get_default_model, get_model, list_models, registry, resolve_vllm_command
from embedding_service import embedding_service
from config import settings
from vllm_controller import _should_suppress_vllm_log, find_available_port, is_port_in_use, vllm_controller
from sglang_controller import SGLangController, Worker, sglang_controller
from scheduler import ParallelScheduler


class TestModelsCatalog(unittest.TestCase):
    def test_catalog_loaded_from_json(self):
        all_entries = registry.get_all_entries()
        self.assertGreaterEqual(len(all_entries), 27)

        # Check default LLM dynamically
        default_llm = get_default_model("llm")
        self.assertIsNotNone(default_llm)
        self.assertTrue(default_llm.default)
        self.assertEqual(default_llm.type, "llm")
        self.assertEqual(default_llm.id, "Qwen2.5-7B-Instruct_INT4_AWQ")
        self.assertEqual(default_llm.name, "Qwen 2.5 7B Instruct (INT4 AWQ)")
        self.assertEqual(default_llm.quantization, "INT4 AWQ")
        self.assertIn("General Candidate Screening", default_llm.good_for)

    def test_dedicated_embedding_service(self):
        # Single dedicated embedder configured in settings
        self.assertEqual(settings.EMBEDDING_MODEL_ID, "nomic-ai/nomic-embed-text-v1.5")
        self.assertEqual(embedding_service.model_id, "nomic-ai/nomic-embed-text-v1.5")

        # Test sync embedding mock output
        results = embedding_service._sync_embed(["Hello world", "Test sentence"])
        self.assertEqual(len(results), 2)
        self.assertEqual(len(results[0]), 768)

    def test_fields_projection(self):
        # Default public fields: excludes pull, enabled, path
        models = list_models(model_type="llm")
        first = models[0]
        self.assertIn("id", first)
        self.assertIn("name", first)
        self.assertIn("size", first)
        self.assertIn("quantization", first)
        self.assertIn("advantages", first)
        self.assertIn("good_for", first)
        self.assertNotIn("pull", first)
        self.assertNotIn("enabled", first)
        self.assertNotIn("path", first)

        # Explicit projection: only id and name
        projected = list_models(model_type="llm", fields=["id", "name"])
        first_proj = projected[0]
        self.assertEqual(set(first_proj.keys()), {"id", "name"})

    def test_vllm_command_generation(self):
        model = get_model("Qwen2.5-7B-Instruct_INT4_AWQ")
        cmd = resolve_vllm_command(model)
        self.assertIn("vllm.entrypoints.openai.api_server", cmd)
        self.assertIn("--quantization", cmd)
        self.assertIn("awq", cmd)
        self.assertIn("--port", cmd)
        self.assertIn(str(settings.VLLM_INTERNAL_PORT), cmd)

        # Test explicit custom port
        cmd_custom = resolve_vllm_command(model, port=8005)
        self.assertIn("--port", cmd_custom)
        self.assertIn("8005", cmd_custom)

    def test_port_utilities(self):
        # find_available_port should return an integer >= 10000
        free_port = find_available_port(10000)
        self.assertIsInstance(free_port, int)
        self.assertGreaterEqual(free_port, 10000)

    def test_vllm_controller_dynamic_base_url(self):
        # Default base_url
        vllm_controller.active_port = None
        self.assertEqual(vllm_controller.base_url, f"http://{settings.VLLM_INTERNAL_HOST}:{settings.VLLM_INTERNAL_PORT}")

        # When active_port is assigned dynamically
        vllm_controller.active_port = 8003
        self.assertEqual(vllm_controller.base_url, f"http://{settings.VLLM_INTERNAL_HOST}:8003")
        vllm_controller.active_port = None

    def test_log_suppression(self):
        self.assertTrue(_should_suppress_vllm_log("Route: /v1/chat/completions, Methods: POST"))
        self.assertTrue(_should_suppress_vllm_log("Attempted to load weight layers.0.mlp.down_proj.scales with dtype torch.float16"))
        self.assertTrue(_should_suppress_vllm_log("FutureWarning: The pynvml package is deprecated."))
        self.assertTrue(_should_suppress_vllm_log("Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, Running: 0 reqs"))
        self.assertFalse(_should_suppress_vllm_log("Application startup complete."))
        self.assertFalse(_should_suppress_vllm_log("Starting vLLM server on http://127.0.0.1:8002"))


class TestSGLangLRU(unittest.TestCase):
    def test_selects_oldest_idle_unpinned_worker(self):
        controller = SGLangController()
        controller.workers = {
            "oldest": Worker("oldest", 30001, last_used_at=1),
            "newer": Worker("newer", 30002, last_used_at=2),
            "active": Worker("active", 30003, last_used_at=0, active_requests=1),
            "pinned": Worker("pinned", 30004, last_used_at=0, pinned=True),
        }

        self.assertEqual(controller.select_lru_victim(), "oldest")
        self.assertEqual(controller.select_lru_victim(exclude={"oldest"}), "newer")

    def test_has_no_victim_when_all_workers_are_protected(self):
        controller = SGLangController()
        controller.workers = {
            "active": Worker("active", 30001, active_requests=1),
            "pinned": Worker("pinned", 30002, pinned=True),
        }

        self.assertIsNone(controller.select_lru_victim())

    def test_mock_load_evicts_lru_worker_when_reservation_needs_space(self):
        controller = SGLangController()
        controller.workers["old"] = Worker("old", 30001, last_used_at=1)
        controller.reserved_mb["old"] = 100
        model = get_model("Qwen2.5-3B-Instruct_INT4_AWQ")
        available = Mock(side_effect=[0, 0, 1000, 1000])

        with patch.object(controller, "estimate_worker_memory_mb", return_value=100), \
             patch.object(controller, "available_resident_mb", available), \
             patch.object(controller, "_available_port", return_value=30002):
            loaded = asyncio.run(controller.load(model))

        self.assertTrue(loaded)
        self.assertNotIn("old", controller.workers)
        self.assertIn(model.id, controller.workers)
        self.assertEqual(controller.evictions[0]["model_id"], "old")
        self.assertEqual(controller.evictions[0]["reason"], "lru_eviction")

    def test_idle_timeout_unloads_worker_after_chat_completes(self):
        async def scenario():
            unloaded_events = []
            controller = SGLangController(
                idle_timeout_seconds=0.05,
                on_worker_unloaded=lambda mid: unloaded_events.append(mid),
            )
            model = get_model("Qwen2.5-3B-Instruct_INT4_AWQ")
            with patch.object(controller, "estimate_worker_memory_mb", return_value=100), \
                 patch.object(controller, "available_resident_mb", return_value=10000), \
                 patch.object(controller, "_available_port", return_value=30001):
                loaded = await controller.load(model, reserve_active=True)
                self.assertTrue(loaded)
                self.assertEqual(controller.workers[model.id].active_requests, 1)

                # Still active: should not unload while request is running
                await asyncio.sleep(0.08)
                self.assertTrue(controller.is_loaded(model.id))

                # Complete chat request -> active_requests=0 -> triggers idle timer
                await controller.release_worker(model.id, 0)
                await asyncio.sleep(0.12)

            self.assertFalse(controller.is_loaded(model.id))
            self.assertNotIn(model.id, controller.workers)
            self.assertEqual(unloaded_events, [model.id])
            self.assertEqual(controller.evictions[-1]["reason"], "idle_timeout")

        asyncio.run(scenario())

    def test_idle_timer_resets_when_new_request_arrives_and_respects_pin(self):
        async def scenario():
            controller = SGLangController(idle_timeout_seconds=0.08)
            model = get_model("Qwen2.5-3B-Instruct_INT4_AWQ")
            with patch.object(controller, "estimate_worker_memory_mb", return_value=100), \
                 patch.object(controller, "available_resident_mb", return_value=10000), \
                 patch.object(controller, "_available_port", return_value=30001):
                await controller.load(model, reserve_active=False)
                await asyncio.sleep(0.03)
                # New request arrives before timeout -> cancels idle timer
                self.assertTrue(await controller.acquire_worker(model.id))
                await asyncio.sleep(0.08)
                self.assertTrue(controller.is_loaded(model.id))

                # Pinning prevents idle unload after release
                await controller.set_pinned(model.id, True)
                await controller.release_worker(model.id, 0)
                await asyncio.sleep(0.12)
                self.assertTrue(controller.is_loaded(model.id))

                # Unpinning schedules idle unload and clears worker
                await controller.set_pinned(model.id, False)
                await asyncio.sleep(0.12)
                self.assertFalse(controller.is_loaded(model.id))

        asyncio.run(scenario())

    def test_unload_kills_sglang_process_group_immediately(self):
        async def scenario():
            controller = SGLangController()
            fake_proc = Mock()
            fake_proc.pid = 424242
            fake_proc.returncode = None
            fake_proc.wait = AsyncMock(return_value=-9)
            controller.workers["m1"] = Worker("m1", 30001, process=fake_proc)
            controller.reserved_mb["m1"] = 500

            with patch.object(settings, "MOCK_MODE", False), \
                 patch("sglang_controller.os.getpgid", return_value=424242) as mock_getpgid, \
                 patch("sglang_controller.os.killpg") as mock_killpg:
                unloaded = await controller.unload("m1", reason="manual")

            self.assertTrue(unloaded)
            mock_getpgid.assert_called_once_with(424242)
            mock_killpg.assert_called_once_with(424242, signal.SIGKILL)
            fake_proc.wait.assert_awaited_once()
            self.assertNotIn("m1", controller.workers)
            self.assertNotIn("m1", controller.reserved_mb)

        asyncio.run(scenario())

    def test_parallel_scheduler_preempts_idle_model_and_reports_idle_status(self):
        async def scenario():
            sched = ParallelScheduler()
            m1 = "Qwen2.5-3B-Instruct_INT4_AWQ"
            m2 = "Qwen2.5-7B-Instruct_INT4_AWQ"
            with patch.object(settings, "GPU_MEMORY_BUDGET_MB", 150), \
                 patch.object(settings, "IDLE_UNLOAD_TIMEOUT", 300), \
                 patch.object(sglang_controller, "estimate_worker_memory_mb", return_value=100), \
                 patch("sglang_controller.get_gpu_memory_info", return_value={"available": False}):
                try:
                    acquired1 = await sched.acquire_slot(m1)
                    self.assertEqual(acquired1, m1)
                    await sched.release_slot(m1)

                    status = sched.get_status()
                    self.assertEqual(status["idle_unload_timeout_seconds"], 300)
                    self.assertIn(m1, status["workers"])
                    self.assertIsNotNone(status["workers"][m1]["idle_unload_in_seconds"])

                    # Requesting m2 when budget (150) cannot hold both (100+100) preempts idle m1 immediately
                    acquired2 = await sched.acquire_slot(m2)
                    self.assertEqual(acquired2, m2)
                    self.assertNotIn(m1, sglang_controller.workers)
                    self.assertIn(m2, sglang_controller.workers)
                    await sched.release_slot(m2)
                finally:
                    await sglang_controller.stop_all()

        asyncio.run(scenario())

    def test_parallel_scheduler_serves_concurrent_same_model_warm_and_cold_race(self):
        async def scenario():
            sched = ParallelScheduler()
            m1 = "Qwen2.5-7B-Instruct_INT4_AWQ"
            with patch.object(settings, "MAX_LOADING_WORKERS", 2), \
                 patch.object(settings, "GPU_MEMORY_BUDGET_MB", 10000), \
                 patch.object(sglang_controller, "estimate_worker_memory_mb", return_value=100), \
                 patch("sglang_controller.get_gpu_memory_info", return_value={"available": False}):
                try:
                    # Cold-start race: 2 concurrent requests to same unloaded model
                    r1, r2 = await asyncio.gather(sched.acquire_slot(m1), sched.acquire_slot(m1))
                    self.assertEqual((r1, r2), (m1, m1))
                    self.assertEqual(len(sglang_controller.workers), 1)
                    self.assertEqual(sglang_controller.workers[m1].active_requests, 2)
                    await sched.release_slot(m1)
                    await sched.release_slot(m1)
                    self.assertEqual(sglang_controller.workers[m1].active_requests, 0)

                    # Warm concurrent: 2 concurrent requests to same loaded model
                    w1, w2 = await asyncio.gather(sched.acquire_slot(m1), sched.acquire_slot(m1))
                    self.assertEqual((w1, w2), (m1, m1))
                    self.assertEqual(sglang_controller.workers[m1].active_requests, 2)
                    await sched.release_slot(m1)
                    await sched.release_slot(m1)
                finally:
                    await sglang_controller.stop_all()

        asyncio.run(scenario())

    def test_parallel_scheduler_queues_when_active_then_preempts_when_idle(self):
        async def scenario():
            sched = ParallelScheduler()
            m1 = "Qwen2.5-3B-Instruct_INT4_AWQ"
            m2 = "Qwen2.5-7B-Instruct_INT4_AWQ"
            with patch.object(settings, "GPU_MEMORY_BUDGET_MB", 150), \
                 patch.object(settings, "IDLE_UNLOAD_TIMEOUT", 300), \
                 patch.object(sglang_controller, "estimate_worker_memory_mb", return_value=100), \
                 patch("sglang_controller.get_gpu_memory_info", return_value={"available": False}):
                try:
                    await sched.acquire_slot(m1)
                    self.assertEqual(sglang_controller.workers[m1].active_requests, 1)

                    # m1 is active, so m2 cannot evict it yet and must queue
                    task_m2 = asyncio.create_task(sched.acquire_slot(m2, timeout=5.0))
                    await asyncio.sleep(0.1)
                    self.assertFalse(task_m2.done())
                    self.assertIn(m1, sglang_controller.workers)

                    # Releasing m1 makes it idle -> queued m2 wakes up, evicts m1, and loads
                    await sched.release_slot(m1)
                    result = await task_m2
                    self.assertEqual(result, m2)
                    self.assertNotIn(m1, sglang_controller.workers)
                    self.assertIn(m2, sglang_controller.workers)
                    self.assertEqual(sglang_controller.evictions[-1]["model_id"], m1)
                    self.assertEqual(sglang_controller.evictions[-1]["reason"], "lru_eviction")
                    await sched.release_slot(m2)
                finally:
                    await sglang_controller.stop_all()

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
