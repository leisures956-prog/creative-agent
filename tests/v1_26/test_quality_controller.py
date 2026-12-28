from creative_agent.article_video.v1_24.quality_gate import (
    evaluate_quality,
)
from creative_agent.workflow.v1_26_quality_controller import (
    decide_quality_recovery,
)


def test_passed_quality_is_accepted():
    gate = evaluate_quality(
        "dog_park",
        {
            "subject_consistency": 1,
            "action_reasonableness": 1,
            "motion_naturalness": 1,
            "deformation_free": 1,
            "text_free": 1,
            "scene_transition": 1,
        },
    )

    decision = decide_quality_recovery(gate, attempt=0)

    assert decision.action == "accept"
    assert decision.prompt_mode == "original"


def test_deformation_uses_hand_free_fallback():
    gate = evaluate_quality(
        "cats_story",
        {
            "subject_consistency": 1,
            "action_reasonableness": 1,
            "motion_naturalness": 1,
            "deformation_free": 0,
            "text_free": 1,
            "scene_transition": 1,
        },
    )

    decision = decide_quality_recovery(gate, attempt=0)

    assert decision.action == "fallback"
    assert decision.prompt_mode == "hand_free"


def test_repeated_failure_is_rejected():
    gate = evaluate_quality(
        "cats_story",
        {
            "subject_consistency": 1,
            "action_reasonableness": 1,
            "motion_naturalness": 1,
            "deformation_free": 0,
            "text_free": 1,
            "scene_transition": 1,
        },
    )

    decision = decide_quality_recovery(gate, attempt=1)

    assert decision.action == "reject"
