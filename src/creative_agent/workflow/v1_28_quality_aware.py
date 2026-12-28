from __future__ import annotations

from collections.abc import Callable
from typing import Any

from creative_agent.article_video.v1_24.quality_gate import (
    QualityGateResult,
)
from creative_agent.workflow.v1_27_quality_executor import (
    execute_with_quality_recovery,
)


class QualityAwareCreativeWorkflow:
    def __init__(
        self,
        workflow: Any,
        evaluator: Callable[
            [dict[str, Any], str],
            QualityGateResult,
        ],
        max_attempts: int = 1,
    ) -> None:
        self.workflow = workflow
        self.evaluator = evaluator
        self.max_attempts = max_attempts

    def run(
        self,
        request: str,
        image_ref: str | None = None,
    ) -> dict[str, Any]:
        def generate(prompt_mode: str) -> dict[str, Any]:
            effective_request = request

            if prompt_mode == "hand_free":
                effective_request = (
                    request.rstrip("。")
                    + "；主人在画面外抚摸，"
                    "手和手臂不进入画面。"
                )

            result = self.workflow.run(
                request=effective_request,
                image_ref=image_ref,
            )

            return {
                "prompt_mode": prompt_mode,
                "request": effective_request,
                "result": result,
            }

        def evaluate(
            artifact: dict[str, Any],
        ) -> QualityGateResult:
            return self.evaluator(
                artifact["result"],
                artifact["prompt_mode"],
            )

        execution = execute_with_quality_recovery(
            generate=generate,
            evaluate=evaluate,
            max_attempts=self.max_attempts,
        )

        return {
            "status": execution.status,
            "attempts": execution.attempts,
            "workflow_result": (
                execution.artifact["result"]
                if execution.artifact is not None
                else None
            ),
            "quality_trace": list(execution.trace),
        }
