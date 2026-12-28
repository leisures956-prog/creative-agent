from __future__ import annotations

import json
from pathlib import Path

from creative_agent.article_video.v1_24.quality_gate import (
    evaluate_quality,
)
from creative_agent.workflow.v1_28_quality_aware import (
    QualityAwareCreativeWorkflow,
)


class FakeWorkflow:
    def __init__(self):
        self.calls = []

    def run(self, request, image_ref=None):
        self.calls.append(
            {
                "request": request,
                "image_ref": image_ref,
            }
        )
        return {
            "request": request,
            "image_ref": image_ref,
        }


def gate(passed: bool):
    return evaluate_quality(
        "cats_story",
        {
            "subject_consistency": 1,
            "action_reasonableness": 1,
            "motion_naturalness": 1,
            "deformation_free": int(passed),
            "text_free": 1,
            "scene_transition": 1,
        },
        source="v1_28_smoke",
    )


def main() -> None:
    workflow = FakeWorkflow()

    wrapper = QualityAwareCreativeWorkflow(
        workflow=workflow,
        evaluator=lambda result, mode: (
            gate(mode == "hand_free")
        ),
    )

    result = wrapper.run(
        request="生成主人抚摸猫咪的视频",
        image_ref="cat.jpg",
    )

    summary = {
        "version": "v1.28",
        "mode": "quality_aware_workflow_smoke",
        "gpu_used": False,
        "result": result,
        "workflow_calls": workflow.calls,
        "expected": {
            "status": "accepted",
            "attempts": 2,
            "fallback_prompt_contains": "画面外",
        },
    }

    output = Path(
        "results/v1.28/v1_28_quality_aware_smoke.json"
    )
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", output)


if __name__ == "__main__":
    main()
