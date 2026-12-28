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
    )


def test_original_generation_is_accepted():
    modes = []

    result = execute_with_quality_recovery(
        generate=lambda mode: modes.append(mode) or {
            "mode": mode,
        },
        evaluate=lambda artifact: passed_gate("dog_park"),
    )

    assert result.status == "accepted"
    assert result.attempts == 1
    assert modes == ["original"]


def test_failed_original_uses_hand_free_fallback():
    modes = []

    result = execute_with_quality_recovery(
        generate=lambda mode: modes.append(mode) or {
            "mode": mode,
        },
        evaluate=lambda artifact: (
            passed_gate("cats_story")
            if artifact["mode"] == "hand_free"
            else failed_gate("cats_story")
        ),
    )

    assert result.status == "accepted"
    assert result.attempts == 2
    assert modes == ["original", "hand_free"]
    assert result.trace[1]["decision"]["executed_prompt_mode"] == "hand_free"
    assert result.trace[1]["decision"]["prompt_mode"] == "hand_free"


def test_failed_fallback_is_rejected():
    result = execute_with_quality_recovery(
        generate=lambda mode: {"mode": mode},
        evaluate=lambda artifact: failed_gate("cats_story"),
    )

    assert result.status == "rejected"
    assert result.attempts == 2
