from __future__ import annotations

import json
from pathlib import Path

from creative_agent.article_video.v1_24.quality_gate import (
    evaluate_quality,
)
from creative_agent.workflow.v1_26_quality_controller import (
    decide_quality_recovery,
)


ALL_PASS = {
    "subject_consistency": 1,
    "action_reasonableness": 1,
    "motion_naturalness": 1,
    "deformation_free": 1,
    "text_free": 1,
    "scene_transition": 1,
}

HAND_DEFORMATION = {
    **ALL_PASS,
    "deformation_free": 0,
}


def main() -> None:
    cases = [
        ("cats_story", HAND_DEFORMATION),
        ("dog_park", ALL_PASS),
        ("cafe_story", ALL_PASS),
    ]

    rows = []

    for case_id, scores in cases:
        gate = evaluate_quality(
            case_id=case_id,
            scores=scores,
            source="v1_26_controller_smoke",
        )

        initial = decide_quality_recovery(
            gate=gate,
            attempt=0,
            max_attempts=1,
        )

        after_retry = decide_quality_recovery(
            gate=gate,
            attempt=1,
            max_attempts=1,
        )

        rows.append(
            {
                "case_id": case_id,
                "quality_gate": gate.to_dict(),
                "initial_decision": initial.to_dict(),
                "after_retry_decision": after_retry.to_dict(),
            }
        )

    summary = {
        "version": "v1.26",
        "mode": "quality_controller_smoke",
        "gpu_used": False,
        "rows": rows,
        "expected": {
            "cats_story_initial": "fallback",
            "dog_park_initial": "accept",
            "cafe_story_initial": "accept",
            "cats_story_after_retry": "reject",
        },
    }

    output = Path(
        "results/v1.26/v1_26_controller_smoke.json"
    )
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", output)


if __name__ == "__main__":
    main()
