from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from services.llm import LLMClient

load_dotenv()

app = FastAPI()
client = LLMClient()


class HealthResponse(BaseModel):
    status: str
    p50_ms: float | None
    p95_ms: float | None
    total_requests: int | None
    retries: int
    fallbacks: int
    avg_prompt_tokens: float | None
    avg_completion_tokens: float | None


@app.get("/")
def root():
    return {"status": "ok", "message": "Use /health for metrics"}


@app.get("/health", response_model=HealthResponse)
def health():
    metrics_file = client.config.metrics_file
    metrics = None
    if metrics_file and os.path.exists(metrics_file):
        try:
            import json

            with open(metrics_file, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = None
    if metrics is None:
        metrics = client.metrics()
    return HealthResponse(
        status="ok",
        p50_ms=metrics.get("p50_ms"),
        p95_ms=metrics.get("p95_ms"),
        total_requests=metrics.get("total_requests"),
        retries=client.retries,
        fallbacks=client.fallbacks,
        avg_prompt_tokens=metrics.get("avg_prompt_tokens"),
        avg_completion_tokens=metrics.get("avg_completion_tokens"),
    )
