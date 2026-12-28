
from __future__ import annotations

from pathlib import Path
from typing import Any


def _resolve(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def evaluate_multiscene_report(
    report: dict[str, Any],
    media_info: dict[str, Any] | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    root = project_root or Path.cwd()
    segments = report.get("segments", [])

    checks: dict[str, bool] = {}

    checks["scene_count"] = (
        report.get("planned_scene_count") == report.get("generated_scene_count")
        == len(segments)
        and len(segments) > 0
    )

    checks["all_real_images"] = all(
        row.get("image", {}).get("real_generation") is True
        for row in segments
    )

    checks["all_real_videos"] = all(
        row.get("video", {}).get("real_generation") is True
        for row in segments
    )

    checks["image_files_exist"] = all(
        (_resolve(root, row.get("image", {}).get("uri")) or Path()).is_file()
        for row in segments
    )

    checks["video_files_exist"] = all(
        (_resolve(root, row.get("video", {}).get("uri")) or Path()).is_file()
        for row in segments
    )

    checks["source_image_binding"] = all(
        row.get("video", {})
        .get("metadata", {})
        .get("source_image_ref")
        == row.get("image", {}).get("uri")
        for row in segments
    )

    checks["segment_duration_close"] = all(
        abs(
            float(row.get("video", {}).get("duration_sec", 0))
            - float(row.get("planned_duration_sec", 0))
        ) <= 0.2
        for row in segments
    )

    forbidden = (
        "cyberpunk",
        "purple,blue",
        "centered product shot",
        "mock-reference",
    )

    checks["prompt_clean"] = all(
        not any(
            term in row.get("prompt", "")
            for term in forbidden
        )
        for row in segments
    )

    assembled = _resolve(root, report.get("assembled_video"))
    checks["assembled_video_exists"] = (
        assembled is not None and assembled.is_file()
    )

    if media_info:
        stream = (media_info.get("streams") or [{}])[0]
        fmt = media_info.get("format") or {}

        checks["assembled_media_valid"] = (
            int(stream.get("width", 0)) > 0
            and int(stream.get("height", 0)) > 0
            and int(stream.get("nb_frames", 0)) > 0
            and float(fmt.get("duration", 0)) > 0
        )

        expected_duration = sum(
            float(row.get("planned_duration_sec", 0))
            for row in segments
        )
        checks["assembled_duration_close"] = abs(
            float(fmt.get("duration", 0)) - expected_duration
        ) <= 0.5

    manual_rubric = {
        "subject_consistency": None,
        "motion_naturalness": None,
        "deformation_free": None,
        "text_artifact_free": None,
        "scene_transition_quality": None,
    }

    return {
        "version": "v1.22",
        "automatic_checks": checks,
        "automatic_pass": all(checks.values()),
        "manual_rubric": manual_rubric,
        "manual_review_required": True,
        "note": (
            "Automatic checks verify artifact binding and media structure. "
            "Visual quality still requires human review."
        ),
    }
