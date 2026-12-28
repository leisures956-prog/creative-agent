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
        self.calls.append(request)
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
    )


def test_original_request_is_accepted():
    workflow = FakeWorkflow()

    wrapper = QualityAwareCreativeWorkflow(
        workflow=workflow,
        evaluator=lambda result, mode: gate(True),
    )

    result = wrapper.run(
        "根据参考图生成宠物视频",
        image_ref="cat.jpg",
    )

    assert result["status"] == "accepted"
    assert result["attempts"] == 1
    assert len(workflow.calls) == 1


def test_failed_request_uses_hand_free_fallback():
    workflow = FakeWorkflow()

    wrapper = QualityAwareCreativeWorkflow(
        workflow=workflow,
        evaluator=lambda result, mode: (
            gate(mode == "hand_free")
        ),
    )

    result = wrapper.run("生成主人抚摸猫咪的视频")

    assert result["status"] == "accepted"
    assert result["attempts"] == 2
    assert len(workflow.calls) == 2
    assert "画面外" in workflow.calls[1]


def test_repeated_quality_failure_is_rejected():
    workflow = FakeWorkflow()

    wrapper = QualityAwareCreativeWorkflow(
        workflow=workflow,
        evaluator=lambda result, mode: gate(False),
    )

    result = wrapper.run("生成主人抚摸猫咪的视频")

    assert result["status"] == "rejected"
    assert result["attempts"] == 2
