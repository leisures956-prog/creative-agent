from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


QUALITY_DIMENSIONS = (
    "subject_consistency",
    "action_reasonableness",
    "motion_naturalness",
    "deformation_free",
    "text_free",
    "scene_transition",
)


@dataclass(frozen=True)
class QualityGateResult:
    case_id: str
    passed: bool
    score: int
    total: int
    failed_dimensions: tuple[str, ...]
    source: str

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "score": self.score,
            "total": self.total,
            "failed_dimensions": list(self.failed_dimensions),
            "source": self.source,
        }


def evaluate_quality(
    case_id: str,
    scores: Mapping[str, bool | int],
    source: str = "manual",
) -> QualityGateResult:
    normalized = {
        dimension: bool(scores.get(dimension, False))
        for dimension in QUALITY_DIMENSIONS
    }

    failed = tuple(
        dimension
        for dimension, passed in normalized.items()
        if not passed
    )

    score = sum(normalized.values())

    return QualityGateResult(
        case_id=case_id,
        passed=not failed,
        score=score,
        total=len(QUALITY_DIMENSIONS),
        failed_dimensions=failed,
        source=source,
    )
