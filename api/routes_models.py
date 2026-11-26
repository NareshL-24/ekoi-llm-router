"""
Model catalog & health routes.
Exposes configurable model listing with customizable field selection,
Ollama tags, OpenAI models, and GPU health stats.
"""

from __future__ import annotations

import time
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse

from models_catalog import get_default_model, list_models, registry
from scheduler import scheduler
from vllm_controller import get_gpu_memory_info, vllm_controller

router = APIRouter()


@router.get("/api/models")
@router.get("/models")
async def get_models(
    fields: Optional[str] = Query(
        None,
        description="Comma-separated list of fields to include (e.g. 'id,name' or 'id,name,size,quantization,good_for')",
    ),
    type: Optional[str] = Query(None, description="Filter by 'llm' or 'embedding'"),
    include_disabled: bool = Query(False, description="Whether to include disabled models"),
):
    """
    Central model endpoint. Returns all registered models from models.json.
    Supports dynamic projection via 'fields' parameter and type filtering.
    Internal fields (pull, enabled, path) are excluded unless explicitly requested.
    """
    field_list: Optional[List[str]] = None
    if fields:
        field_list = [f.strip() for f in fields.split(",") if f.strip()]

    models = list_models(
        model_type=type,
        include_disabled=include_disabled,
        fields=field_list,
    )
    return JSONResponse({"models": models})


@router.get("/api/models/default")
async def get_default(
    type: str = Query("llm", description="Model type: 'llm' or 'embedding'"),
    fields: Optional[str] = Query(None, description="Comma-separated list of fields to include"),
):
    """Return the designated default model for the requested type."""
    model_entry = get_default_model(type)
    if not model_entry:
        raise HTTPException(status_code=404, detail=f"No default model configured for type '{type}'")

    field_list: Optional[List[str]] = None
    if fields:
        field_list = [f.strip() for f in fields.split(",") if f.strip()]

    return JSONResponse({"model": model_entry.to_dict(fields=field_list)})


@router.get("/api/tags")
async def ollama_tags():
    """
    Ollama-compatible /api/tags endpoint.
    Used by clients expecting Ollama response format.
    """
    all_entries = registry.get_all_entries()
    models_list = []
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    for m in all_entries:
        if not m.enabled:
            continue
        models_list.append(
            {
                "name": m.id,
                "model": m.id,
                "modified_at": now_iso,
                "size": 0,
                "digest": m.id,
                "details": {
                    "parent_model": "",
                    "format": "safetensors",
                    "family": m.type,
                    "parameter_size": m.size,
                    "quantization_level": m.quantization,
                },
            }
        )

    return JSONResponse({"models": models_list})


@router.get("/v1/models")
async def openai_models():
    """OpenAI compatible /v1/models endpoint."""
    all_entries = registry.get_all_entries()
    data = [
        {
            "id": m.id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "ekoi-llm-router",
            "permission": [],
            "root": m.id,
            "parent": None,
        }
        for m in all_entries
        if m.enabled
    ]
    return JSONResponse({"object": "list", "data": data})


@router.get("/health")
async def health_check():
    """Router health check and GPU telemetry."""
    return JSONResponse(
        {
            "status": "healthy",
            "scheduler": scheduler.get_status(),
            "gpu": get_gpu_memory_info(),
        }
    )


@router.get("/models/loaded")
async def loaded_models():
    status = scheduler.get_status()
    return JSONResponse({"models": status["loaded_models"], "workers": status["workers"]})


@router.get("/gpu/status")
async def gpu_status():
    from sglang_controller import sglang_controller, get_gpu_memory_info

    gpu = get_gpu_memory_info()
    gpu["reserved_mb"] = sum(sglang_controller.reserved_mb.values())
    return JSONResponse(gpu)


@router.get("/scheduler/status")
async def scheduler_status():
    return JSONResponse(scheduler.get_status())


@router.post("/models/load")
async def load_model(payload: dict):
    model_id = payload.get("model") or payload.get("model_id")
    from models_catalog import get_model

    model = get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    from sglang_controller import sglang_controller

    eviction_count_before = len(sglang_controller.evictions)
    try:
        success = await sglang_controller.load(model)
    finally:
        await scheduler.pump_queue()
    if not success:
        detail = sglang_controller.last_errors.get(model_id, "SGLang worker failed to load")
        raise HTTPException(status_code=503, detail=detail)
    evicted_models = [entry["model_id"] for entry in sglang_controller.evictions[eviction_count_before:]]
    return JSONResponse({"status": "loaded", "model": model_id, "evicted_models": evicted_models})


@router.post("/models/unload")
async def unload_model_by_id(payload: dict):
    if payload.get("all"):
        await scheduler.unload(None)
        return JSONResponse({"status": "unloaded", "model": "all_idle"})
    model_id = payload.get("model") or payload.get("model_id")
    if not model_id:
        raise HTTPException(status_code=422, detail="model or model_id is required")
    success = await scheduler.unload(model_id)
    if not success:
        raise HTTPException(status_code=409, detail="Model is pinned or has active requests")
    return JSONResponse({"status": "unloaded", "model": model_id})


@router.post("/models/pin")
async def pin_model(payload: dict):
    model_id = payload.get("model") or payload.get("model_id")
    await scheduler.pin(model_id)
    return JSONResponse({"status": "pinned", "model": model_id})


@router.post("/models/unpin")
async def unpin_model(payload: dict):
    model_id = payload.get("model") or payload.get("model_id")
    await scheduler.unpin(model_id)
    return JSONResponse({"status": "unpinned", "model": model_id})


@router.get("/metrics")
async def metrics():
    status = scheduler.get_status()
    gpu = status["gpu"]
    lines = [
        "# HELP ekoi_active_requests Active chat requests",
        "# TYPE ekoi_active_requests gauge",
        f"ekoi_active_requests {status['active_requests']}",
        "# HELP ekoi_queued_requests Requests waiting for VRAM or a worker",
        "# TYPE ekoi_queued_requests gauge",
        f"ekoi_queued_requests {status['queued_requests']}",
        "# HELP ekoi_loaded_models Resident SGLang worker count",
        "# TYPE ekoi_loaded_models gauge",
        f"ekoi_loaded_models {len(status['loaded_models'])}",
        "# HELP ekoi_reserved_vram_mb Reserved VRAM budget",
        "# TYPE ekoi_reserved_vram_mb gauge",
        f"ekoi_reserved_vram_mb {status['reserved_mb']}",
    ]
    if gpu.get("available"):
        lines.extend([
            "# HELP ekoi_gpu_vram_total_mb Total GPU VRAM",
            "# TYPE ekoi_gpu_vram_total_mb gauge",
            f"ekoi_gpu_vram_total_mb {gpu['total_mb']}",
            "# HELP ekoi_gpu_vram_used_mb Used GPU VRAM",
            "# TYPE ekoi_gpu_vram_used_mb gauge",
            f"ekoi_gpu_vram_used_mb {gpu['used_mb']}",
            "# HELP ekoi_gpu_utilization_percent GPU compute utilization",
            "# TYPE ekoi_gpu_utilization_percent gauge",
            f"ekoi_gpu_utilization_percent {gpu.get('utilization_pct', 0)}",
        ])
    for model_id, worker in status["workers"].items():
        safe = model_id.replace("\\", "_").replace('"', "_").replace("/", "_")
        lines.append(f'ekoi_model_active_requests{{model="{safe}"}} {worker["active_requests"]}')
        lines.append(f'ekoi_model_weight_vram_mb{{model="{safe}"}} {worker["weight_mb"]}')
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
