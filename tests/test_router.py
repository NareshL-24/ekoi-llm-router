"""
Unit tests for ekoi-llm-router models.json catalog, field projection, and command generation.
Runs without GPU or vLLM dependency.
"""

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch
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
from sglang_controller import SGLangController, Worker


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


if __name__ == "__main__":
    unittest.main()
