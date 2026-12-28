from __future__ import annotations

import json
from pathlib import Path

from creative_agent.article_video.v1_24.quality_gate import (
    evaluate_quality,
)
from creative_agent.workflow.v1_27_quality_executor import (
    execute_with_quality_recovery,
)


def passed_gate(case_id: str):
    return evaluate_quality(
        case_id,
        {
            "subject_consistency": 1,
            "action_reasonableness": 1,
            "motion_naturalness": 1,
            "deformation_free": 1,
            "text_free": 1,
            "scene_transition": 1,
        },
        source="v1_27_smoke",
    )


def failed_gate(case_id: str):
    return evaluate_quality(
        case_id,
        {
            "subject_consistency": 1,
            "action_reasonableness": 1,
            "motion_naturalness": 1,
            "deformation_free": 0,
            "text_free": 1,
            "scene_transition": 1,
        },
        source="v1_27_smoke",
    )


def main() -> None:
    fallback_result = execute_with_quality_recovery(
        generate=lambda mode: {
            "case_id": "cats_story",
            "prompt_mode": mode,
        },
        evaluate=lambda artifact: (
            passed_gate("cats_story")
            if artifact["prompt_mode"] == "hand_free"
            else failed_gate("cats_story")
        ),
    )

    reject_result = execute_with_quality_recovery(
        generate=lambda mode: {
            "case_id": "cats_story",
            "prompt_mode": mode,
        },
        evaluate=lambda artifact: failed_gate("cats_story"),
    )

    summary = {
        "version": "v1.27",
        "mode": "quality_executor_smoke",
        "gpu_used": False,
        "fallback_case": fallback_result.to_dict(),
        "always_fail_case": reject_result.to_dict(),
        "expected": {
            "fallback_case_status": "accepted",
            "fallback_case_attempts": 2,
            "always_fail_case_status": "rejected",
            "always_fail_case_attempts": 2,
        },
    }

    output = Path(
        "results/v1.27/v1_27_quality_executor_smoke.json"
    )
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", output)


if __name__ == "__main__":
    main()
