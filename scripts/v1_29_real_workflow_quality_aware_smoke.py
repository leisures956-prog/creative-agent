from __future__ import annotations

import json
from pathlib import Path

from creative_agent.article_video.v1_24.quality_gate import (
    evaluate_quality,
)
from creative_agent.workflow.runner import CreativeWorkflow
from creative_agent.workflow.v1_28_quality_aware import (
    QualityAwareCreativeWorkflow,
)


class OfflineWorkflowAdapter:
    def __init__(self) -> None:
        self.workflow = CreativeWorkflow()

    def run(
        self,
        request: str,
        image_ref: str | None = None,
    ) -> dict:
        return self.workflow.run_with_offline_assistant(
            request=request,
            image_ref=image_ref,
        )


def evaluate_result(result: dict, mode: str):
    return evaluate_quality(
        case_id="cats_story",
        scores={
            "subject_consistency": 1,
            "action_reasonableness": 1,
            "motion_naturalness": 1,
            "deformation_free": int(mode == "hand_free"),
            "text_free": 1,
            "scene_transition": 1,
        },
        source="v1_29_offline_workflow_smoke",
    )


def main() -> None:
    adapter = OfflineWorkflowAdapter()

    workflow = QualityAwareCreativeWorkflow(
        workflow=adapter,
        evaluator=evaluate_result,
        max_attempts=1,
    )

    result = workflow.run(
        request="根据参考图生成一段主人抚摸猫咪的视频",
        image_ref="real/input/cat.jpg",
    )

    output = {
        "version": "v1.29",
        "mode": "real_workflow_interface_offline_smoke",
        "gpu_used": False,
        "wan_generation": False,
        "result": result,
        "note": (
            "CreativeWorkflow is exercised through its offline assistant; "
            "Wan generation is intentionally disabled."
        ),
    }

    path = Path(
        "results/v1.29/"
        "real_workflow_quality_aware_smoke.json"
    )
    path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(output, ensure_ascii=False, indent=2))
    print("saved:", path)


if __name__ == "__main__":
    main()
