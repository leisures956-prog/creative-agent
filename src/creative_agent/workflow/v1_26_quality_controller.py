from __future__ import annotations

from dataclasses import dataclass

from creative_agent.article_video.v1_24.quality_gate import (
    QualityGateResult,
)


@dataclass(frozen=True)
class RecoveryDecision:
    action: str
    attempt: int
    prompt_mode: str
    reason: str

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "attempt": self.attempt,
            "prompt_mode": self.prompt_mode,
            "reason": self.reason,
        }


def decide_quality_recovery(
    gate: QualityGateResult,
    attempt: int,
    max_attempts: int = 1,
) -> RecoveryDecision:
    if gate.passed:
        return RecoveryDecision(
            action="accept",
            attempt=attempt,
            prompt_mode="original",
            reason="quality gate passed",
        )

    if (
        "deformation_free" in gate.failed_dimensions
        and attempt < max_attempts
    ):
        return RecoveryDecision(
            action="fallback",
            attempt=attempt,
            prompt_mode="hand_free",
            reason="visible hand deformation detected",
        )

    if attempt < max_attempts:
        return RecoveryDecision(
            action="retry",
            attempt=attempt,
            prompt_mode="adjusted",
            reason="quality gate failed",
        )

    return RecoveryDecision(
        action="reject",
        attempt=attempt,
        prompt_mode="none",
        reason="quality gate failed after retries",
    )
