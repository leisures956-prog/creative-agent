from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .error_classifier import ErrorInfo


@dataclass(frozen=True)
class RepairAction:
    changed: bool
    params: dict[str, Any]
    reason: str


class RepairAgent:
    """Deterministic parameter repair used before adding an LLM repair node."""

    def repair(self, tool_name: str, params: dict[str, Any], error: ErrorInfo) -> RepairAction:
        updated = dict(params)
        reasons: list[str] = []

        if error.category != "validation":
            return RepairAction(changed=False, params=updated, reason="no parameter repair for this error")

        if tool_name == "image_to_video":
            image_ref = str(updated.get("image_ref", "")).strip()
            if not image_ref:
                updated["image_ref"] = "repaired-reference.png"
                reasons.append("filled missing image_ref")
            try:
                duration = int(updated.get("duration_seconds", 5))
            except (TypeError, ValueError):
                duration = 5
                reasons.append("reset invalid duration_seconds")
            repaired_duration = max(1, min(duration, 10))
            if repaired_duration != duration:
                reasons.append("clamped duration_seconds to [1, 10]")
            updated["duration_seconds"] = repaired_duration

        elif tool_name == "generate_image":
            if not str(updated.get("prompt", "")).strip():
                updated["prompt"] = "a polished commercial creative"
                reasons.append("filled missing prompt")
            aspect_ratio = str(updated.get("aspect_ratio", "16:9"))
            if aspect_ratio not in {"1:1", "4:3", "16:9", "9:16"}:
                updated["aspect_ratio"] = "16:9"
                reasons.append("reset unsupported aspect_ratio")

        elif tool_name == "optimize_prompt":
            if not str(updated.get("prompt", "")).strip():
                updated["prompt"] = "a polished commercial creative"
                reasons.append("filled missing prompt")

        return RepairAction(
            changed=updated != params,
            params=updated,
            reason="; ".join(reasons) if reasons else "no deterministic repair available",
        )
