from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from creative_agent.article_video.v1_24.quality_gate import (
    QualityGateResult,
)
from creative_agent.workflow.v1_26_quality_controller import (
    decide_quality_recovery,
)


@dataclass(frozen=True)
class QualityExecutionResult:
    status: str
    artifact: Any
    attempts: int
    trace: tuple[dict, ...]

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "artifact": self.artifact,
            "attempts": self.attempts,
            "trace": list(self.trace),
        }


def execute_with_quality_recovery(
    generate: Callable[[str], Any],
    evaluate: Callable[[Any], QualityGateResult],
    max_attempts: int = 1,
) -> QualityExecutionResult:
    trace = []

    for attempt in range(max_attempts + 1):
        prompt_mode = (
            "original"
            if attempt == 0
            else "hand_free"
        )

        artifact = generate(prompt_mode)
        gate = evaluate(artifact)

        decision = decide_quality_recovery(
            gate=gate,
            attempt=attempt,
            max_attempts=max_attempts,
        )

        decision_dict = decision.to_dict()
        decision_dict["executed_prompt_mode"] = prompt_mode

        if decision.action == "accept":
            decision_dict["prompt_mode"] = prompt_mode

        trace.append(
            {
                "attempt": attempt,
                "prompt_mode": prompt_mode,
                "artifact": artifact,
                "quality_gate": gate.to_dict(),
                "decision": decision_dict,
            }
        )

        if decision.action == "accept":
            return QualityExecutionResult(
                status="accepted",
                artifact=artifact,
                attempts=attempt + 1,
                trace=tuple(trace),
            )

        if decision.action in {"fallback", "retry"}:
            continue

        return QualityExecutionResult(
            status="rejected",
            artifact=artifact,
            attempts=attempt + 1,
            trace=tuple(trace),
        )

    return QualityExecutionResult(
        status="rejected",
        artifact=None,
        attempts=max_attempts + 1,
        trace=tuple(trace),
    )
