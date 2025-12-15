from __future__ import annotations

import os
import time
from dataclasses import dataclass
import json
from typing import Callable, Dict, List, Optional

from services.providers import build_provider


def _default_env(key: str, default: str) -> str:
    return os.getenv(key, default)


@dataclass
class LLMConfig:
    model: str = _default_env("LLM_MODEL", "llama-3.1-8b-instant")
    temperature: float = float(_default_env("LLM_TEMPERATURE", "0.4"))
    top_p: float = float(_default_env("LLM_TOP_P", "0.9"))
    max_tokens: int = int(_default_env("LLM_MAX_TOKENS", "256"))
    seed: int = int(_default_env("LLM_SEED", "42"))
    timeout: float = float(_default_env("TIMEOUT_SECONDS", "12"))
    max_retries: int = 2
    backoff_base: float = 0.8
    metrics_file: Optional[str] = _default_env("LLM_METRICS_FILE", None)


@dataclass
class LLMResult:
    content: str
    request_id: Optional[str] = None
    usage: Optional[Dict] = None
    latency_ms: Optional[float] = None
    fallback: bool = False
    error: Optional[str] = None


class LLMClient:
    def __init__(self, config: Optional[LLMConfig] = None, transport: Optional[Callable] = None):
        self.config = config or LLMConfig()
        if transport:
            self.transport = transport
        else:
            self.provider = build_provider(timeout=self.config.timeout)
            self.transport = self._provider_chat
        self.latencies: List[float] = []
        self.fallbacks = 0
        self.retries = 0
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def _provider_chat(self, messages: List[Dict[str, str]]):
        return self.provider.generate(
            messages=messages,
            model=self.config.model,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens,
            stream=False,
            seed=self.config.seed,
            timeout=self.config.timeout,
        )

    def generate(self, messages: List[Dict[str, str]]) -> LLMResult:
        last_error = None
        for attempt in range(self.config.max_retries + 1):
            start = time.time()
            try:
                self.total_requests += 1
                response = self.transport(messages)
                latency_ms = (time.time() - start) * 1000
                self.latencies.append(latency_ms)
                choice = getattr(response, "choices", [None])[0]
                content = None
                if choice:
                    message = getattr(choice, "message", None)
                    if isinstance(message, dict):
                        content = message.get("content")
                    elif message and hasattr(message, "content"):
                        content = message.content  # type: ignore[attr-defined]
                usage = getattr(response, "usage", None)
                if usage and not isinstance(usage, dict):
                    usage = {
                        "prompt_tokens": getattr(usage, "prompt_tokens", None),
                        "completion_tokens": getattr(usage, "completion_tokens", None),
                    }
                if isinstance(usage, dict):
                    self.total_prompt_tokens += usage.get("prompt_tokens", 0) or 0
                    self.total_completion_tokens += usage.get("completion_tokens", 0) or 0
                req_id = getattr(response, "id", None)
                return LLMResult(
                    content=content or "",
                    request_id=req_id,
                    usage=usage,
                    latency_ms=latency_ms,
                    fallback=False,
                    error=None,
                )
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
                is_client_error = status and 400 <= int(status) < 500
                if is_client_error:
                    break
                if attempt < self.config.max_retries:
                    self.retries += 1
                    backoff = self.config.backoff_base * (2 ** attempt)
                    time.sleep(backoff)
                    continue
                break

        self.fallbacks += 1
        return LLMResult(
            content="No pude responder ahora mismo; intentemoslo de nuevo en breve.",
            request_id=None,
            usage=None,
            latency_ms=None,
            fallback=True,
            error=str(last_error) if last_error else "unknown_error",
        )

    def metrics(self) -> Dict[str, Optional[float]]:
        if not self.latencies:
            metrics = {
                "p50_ms": None,
                "p95_ms": None,
                "total_requests": self.total_requests,
                "avg_prompt_tokens": None,
                "avg_completion_tokens": None,
            }
            self._persist_metrics(metrics)
            return metrics
        sorted_lat = sorted(self.latencies)
        idx50 = int(len(sorted_lat) * 0.5)
        idx95 = int(len(sorted_lat) * 0.95) - 1
        idx95 = max(idx95, 0)
        avg_prompt = (
            self.total_prompt_tokens / self.total_requests if self.total_requests else None
        )
        avg_completion = (
            self.total_completion_tokens / self.total_requests if self.total_requests else None
        )
        metrics = {
            "p50_ms": sorted_lat[idx50],
            "p95_ms": sorted_lat[min(idx95, len(sorted_lat) - 1)],
            "total_requests": self.total_requests,
            "avg_prompt_tokens": avg_prompt,
            "avg_completion_tokens": avg_completion,
        }
        self._persist_metrics(metrics)
        return metrics

    def _persist_metrics(self, metrics: Dict[str, Optional[float]]) -> None:
        if not self.config.metrics_file:
            return
        try:
            with open(self.config.metrics_file, "w", encoding="utf-8") as f:
                json.dump(metrics, f)
        except Exception:
            pass
