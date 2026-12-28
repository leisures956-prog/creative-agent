from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .workflow.runner import CreativeWorkflow


class GenerateRequest(BaseModel):
    request: str = Field(min_length=1)
    image_ref: str | None = None
    user_id: str = "default-user"
    enable_recovery: bool = True


class GenerateResponse(BaseModel):
    request_id: str
    ok: bool
    elapsed_ms: float
    result: dict[str, Any]


def create_app(workflow: CreativeWorkflow | None = None) -> FastAPI:
    service = workflow or CreativeWorkflow()
    api = FastAPI(
        title="Creative Agent API",
        version="1.1.0",
        description="Offline-testable Qwen-Agent creative workflow service",
    )

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "creative-agent", "version": "1.1.0"}

    @api.post("/generate", response_model=GenerateResponse)
    def generate(payload: GenerateRequest) -> GenerateResponse:
        started = time.perf_counter()
        result = service.run_with_offline_assistant(
            request=payload.request,
            image_ref=payload.image_ref,
            user_id=payload.user_id,
            enable_recovery=payload.enable_recovery,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        return GenerateResponse(
            request_id=uuid.uuid4().hex[:12],
            ok=bool(result.get("ok")),
            elapsed_ms=round(elapsed_ms, 3),
            result=result,
        )

    return api


app = create_app()
