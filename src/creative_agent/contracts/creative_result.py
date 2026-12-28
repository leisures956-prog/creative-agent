from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


WorkflowStatus = Literal[
    "PLANNED",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
]


class Scene(BaseModel):
    scene_id: str
    duration_sec: float = Field(gt=0)
    narration: str = ""
    visual_prompt: str
    source_image_ref: str | None = None
    transition: str = "cut"
    caption: str = ""


class WorkflowPlan(BaseModel):
    steps: list[str] = Field(default_factory=list)
    scenes: list[Scene] = Field(default_factory=list)
    requires_image_analysis: bool = False
    requires_video_generation: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class Artifact(BaseModel):
    artifact_id: str
    artifact_type: str
    uri: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TraceEvent(BaseModel):
    step: int
    tool_name: str
    status: str
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    error_type: str | None = None
    message: str | None = None


class RecoveryEvent(BaseModel):
    tool_name: str
    error_type: str
    action: str
    attempt: int
    recovered: bool


class QualityReport(BaseModel):
    passed: bool
    checks: dict[str, bool] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


class CreativeResult(BaseModel):
    request_id: str
    status: WorkflowStatus = "PLANNED"
    plan: WorkflowPlan
    artifacts: list[Artifact] = Field(default_factory=list)
    tool_trace: list[TraceEvent] = Field(default_factory=list)
    recovery_events: list[RecoveryEvent] = Field(default_factory=list)
    quality_report: QualityReport
