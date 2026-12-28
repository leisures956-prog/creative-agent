from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return " ".join(_as_text(item) for item in value)
    return str(value) if value is not None else ""


def keyword_recall(value: Any, keywords: Sequence[str]) -> float:
    """Return keyword recall as a lightweight, auditable quality proxy."""

    expected = [str(keyword).strip() for keyword in keywords if str(keyword).strip()]
    if not expected:
        return 1.0
    text = _as_text(value)
    return sum(keyword in text for keyword in expected) / len(expected)


def evaluate_workflow_result(result: Mapping[str, Any], case: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate one workflow result without pretending keywords are semantic gold labels."""

    expected_plan = list(case.get("expected_plan", []))
    actual_plan = list(result.get("plan", []))
    plan_match = not expected_plan or actual_plan == expected_plan

    analysis = result.get("image_analysis", {})
    artifact = result.get("artifact", {})
    subject_recall = keyword_recall(
        analysis.get("subject", "") if isinstance(analysis, Mapping) else "",
        case.get("expected_subject_keywords", []),
    )
    prompt_recall = keyword_recall(
        artifact.get("prompt", "") if isinstance(artifact, Mapping) else "",
        case.get("expected_prompt_keywords", []),
    )

    video_requested = bool(case.get("enable_video", False))
    video_artifact = result.get("video_artifact", {})
    video_ok = bool(video_artifact.get("artifact_id")) if video_requested else None

    return {
        "ok": bool(result.get("ok")),
        "plan_match": plan_match,
        "subject_keyword_recall": round(subject_recall, 4),
        "prompt_keyword_recall": round(prompt_recall, 4),
        "video_requested": video_requested,
        "video_ok": video_ok,
        "actual_plan": actual_plan,
        "mode": result.get("mode"),
    }

