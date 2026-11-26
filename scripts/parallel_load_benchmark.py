from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

DEFAULT_MODELS = [
    "Qwen2.5-3B-Instruct_INT4_AWQ",
    "Qwen2.5-7B-Instruct_INT4_AWQ",
    "meta-llama__Llama-3.2-1B-Instruct-AWQ",
    "meta-llama__Llama-3.2-3B-Instruct-AWQ",
]
PROMPTS = [
    "In one sentence, explain what a Python dictionary is.",
    "Name two planets in our solar system and one fact about each.",
    "Write a short, polite meeting reminder.",
    "What is the result of 19 multiplied by 23? Show the arithmetic briefly.",
]


class Benchmark:
    def __init__(self, base_url: str, models: list[str], output: Path, rounds: int):
        self.base_url = base_url.rstrip("/")
        self.models = models
        self.output = output
        self.rounds = rounds
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0))

    def record(self, event: str, **fields: Any) -> None:
        row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        with self.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=True, default=str) + "\n")
        print(json.dumps(row, ensure_ascii=True, default=str))

    async def get_json(self, path: str) -> dict:
        response = await self.client.get(f"{self.base_url}{path}")
        response.raise_for_status()
        return response.json()

    async def snapshot(self) -> dict:
        scheduler, gpu = await asyncio.gather(
            self.get_json("/scheduler/status"), self.get_json("/gpu/status")
        )
        return {"scheduler": scheduler, "gpu": gpu}

    async def capture_worker_metrics(self, workers: dict) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for model_id, worker in workers.items():
            port = worker.get("port")
            if not port:
                continue
            try:
                response = await self.client.get(f"http://127.0.0.1:{port}/metrics", timeout=3.0)
                lines = [
                    line for line in response.text.splitlines()
                    if line and not line.startswith("#")
                    and any(token in line.lower() for token in ("kv", "cache", "running", "queue", "token", "request"))
                ]
                metrics[model_id] = {"http_status": response.status_code, "samples": lines[:30]}
            except Exception as exc:
                metrics[model_id] = {"error": str(exc)}
        return metrics

    async def load_models(self) -> list[str]:
        loaded: list[str] = []
        baseline = await self.snapshot()
        self.record("baseline", **baseline)
        for model_id in self.models:
            before = await self.snapshot()
            started = time.perf_counter()
            try:
                response = await self.client.post(
                    f"{self.base_url}/models/load", json={"model": model_id}
                )
                elapsed = time.perf_counter() - started
                after = await self.snapshot()
                workers = after["scheduler"].get("workers", {})
                self.record(
                    "model_load",
                    model=model_id,
                    http_status=response.status_code,
                    elapsed_seconds=round(elapsed, 3),
                    response=response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text,
                    before=before,
                    after=after,
                    worker_metrics=await self.capture_worker_metrics(workers),
                )
                if response.status_code != 200:
                    self.record("load_stop", model=model_id, reason="load endpoint rejected or failed; stopping further loads")
                    break
                loaded.append(model_id)
            except Exception as exc:
                self.record("load_error", model=model_id, error=str(exc), elapsed_seconds=round(time.perf_counter() - started, 3))
                break
        return loaded

    async def run_chat(self, model_id: str, prompt: str, round_number: int) -> dict:
        started = time.perf_counter()
        try:
            response = await self.client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                    "temperature": 0.2,
                    "stream": False,
                },
            )
            elapsed = time.perf_counter() - started
            result: dict[str, Any] = {
                "model": model_id,
                "round": round_number,
                "http_status": response.status_code,
                "elapsed_seconds": round(elapsed, 3),
            }
            try:
                payload = response.json()
            except Exception:
                payload = {"body": response.text}
            if response.is_success:
                choice = (payload.get("choices") or [{}])[0]
                usage = payload.get("usage") or {}
                completion_tokens = usage.get("completion_tokens")
                result.update({
                    "response_model": payload.get("model"),
                    "completion_tokens": completion_tokens,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "tokens_per_second_e2e": round(completion_tokens / elapsed, 2) if completion_tokens and elapsed else None,
                    "finish_reason": choice.get("finish_reason"),
                    "answer": (choice.get("message") or {}).get("content", "")[:500],
                })
            else:
                result["error"] = payload
            return result
        except Exception as exc:
            return {"model": model_id, "round": round_number, "error": str(exc), "elapsed_seconds": round(time.perf_counter() - started, 3)}

    async def run(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.record("test_start", base_url=self.base_url, models=self.models, rounds=self.rounds, note="Sequential worker loading, then concurrent non-streaming requests; successful workers remain resident.")
        try:
            initial = await self.get_json("/health")
            self.record("router_health", response=initial)
            loaded = await self.load_models()
            for round_number in range(1, self.rounds + 1):
                tasks = [
                    self.run_chat(model_id, PROMPTS[(index + round_number - 1) % len(PROMPTS)], round_number)
                    for index, model_id in enumerate(loaded)
                ]
                results = await asyncio.gather(*tasks)
                current = await self.snapshot()
                self.record(
                    "concurrent_chat_round",
                    round=round_number,
                    results=results,
                    snapshot=current,
                    worker_metrics=await self.capture_worker_metrics(current["scheduler"].get("workers", {})),
                )
            final = await self.snapshot()
            self.record("test_complete", loaded_models=loaded, final=final, worker_metrics=await self.capture_worker_metrics(final["scheduler"].get("workers", {})))
        except Exception as exc:
            self.record("test_error", error=str(exc))
            raise
        finally:
            await self.client.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Load quantized SGLang workers and record parallel inference metrics.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or Path("output") / f"parallel_int4_benchmark_{stamp}.log"
    asyncio.run(Benchmark(args.base_url, args.models, output, args.rounds).run())
    print(f"Benchmark log: {output}")


if __name__ == "__main__":
    main()
