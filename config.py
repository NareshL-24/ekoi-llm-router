"""
Configuration settings for ekoi-llm-router.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Settings:
    # Router public server
    HOST: str = os.getenv("ROUTER_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("ROUTER_PORT", "8080"))

    # SGLang workers
    SGLANG_HOST: str = os.getenv("SGLANG_HOST", "127.0.0.1")
    SGLANG_PORT_START: int = int(os.getenv("SGLANG_PORT_START", "30000"))
    SGLANG_STARTUP_TIMEOUT: int = int(os.getenv("SGLANG_STARTUP_TIMEOUT", "180"))
    SGLANG_MEM_FRACTION_STATIC: float = float(os.getenv("SGLANG_MEM_FRACTION_STATIC", "0.18"))

    # Legacy vLLM variables remain for migration compatibility
    VLLM_INTERNAL_HOST: str = os.getenv("VLLM_INTERNAL_HOST", "127.0.0.1")
    VLLM_INTERNAL_PORT: int = int(os.getenv("VLLM_INTERNAL_PORT", "8001"))
    VLLM_STARTUP_TIMEOUT: int = int(os.getenv("VLLM_STARTUP_TIMEOUT", "180"))
    GPU_MEMORY_UTILIZATION: float = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.85"))
    MAX_MODEL_LEN: int = int(os.getenv("VLLM_MAX_MODEL_LEN", "8192"))
    DISABLE_FLASHINFER_AUTOTUNE: bool = os.getenv("VLLM_DISABLE_FLASHINFER_AUTOTUNE", "true").lower() in ("true", "1", "yes")
    VLLM_ENFORCE_EAGER: bool = os.getenv("VLLM_ENFORCE_EAGER", "false").lower() in ("true", "1", "yes")

    # Dedicated single embedding model on CPU
    EMBEDDING_MODEL_ID: str = os.getenv("EMBEDDING_MODEL_ID", "nomic-ai/nomic-embed-text-v1.5")

    # VRAM and scheduling
    GPU_MEMORY_BUDGET_MB: int = int(os.getenv("GPU_MEMORY_BUDGET_MB", "30000"))
    GPU_MEMORY_SAFETY_MB: int = int(os.getenv("GPU_MEMORY_SAFETY_MB", "1024"))
    MAX_LOADING_WORKERS: int = int(os.getenv("MAX_LOADING_WORKERS", "1"))
    QUEUE_TIMEOUT_SECONDS: float = float(os.getenv("QUEUE_TIMEOUT_SECONDS", "300"))
    IDLE_UNLOAD_TIMEOUT: int = int(os.getenv("IDLE_UNLOAD_TIMEOUT", "300"))
    LRU_UNLOAD_ENABLED: bool = os.getenv("LRU_UNLOAD_ENABLED", "true").lower() in ("true", "1", "yes")
    PIN_MODELS_ON_START: bool = os.getenv("PIN_MODELS_ON_START", "false").lower() in ("true", "1", "yes")

    # Mock / Emulation mode (for non-GPU local testing without spawning vLLM)
    MOCK_MODE: bool = os.getenv("MOCK_MODE", "false").lower() in ("true", "1", "yes")
    REDIS_URL: str = os.getenv("REDIS_URL", "")

    # CORS
    CORS_ORIGINS: List[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", "*").split(",")
            if origin.strip()
        ]
    )

    @property
    def vllm_base_url(self) -> str:
        return f"http://{self.VLLM_INTERNAL_HOST}:{self.VLLM_INTERNAL_PORT}"


settings = Settings()
