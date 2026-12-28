from creative_agent.article_video.v1_24.continuity import (
    ContinuityAnchor,
    build_continuity_prompt,
)
from creative_agent.article_video.v1_24.quality_gate import (
    evaluate_quality,
)


def test_continuity_prompt_contains_entities():
    anchor = ContinuityAnchor.from_values(
        subject="两只虎斑猫",
        required_entities=["粉色沙发", "主人"],
    )

    prompt = build_continuity_prompt(
        "主人轻轻抚摸猫咪",
        anchor,
    )

    assert "两只虎斑猫" in prompt
    assert "粉色沙发" in prompt
    assert "主人" in prompt
    assert "形变" in prompt


def test_continuity_prompt_accepts_previous_frame():
    anchor = ContinuityAnchor.from_values(
        subject="小狗",
        required_entities=["公园", "飞盘"],
    )

    prompt = build_continuity_prompt(
        "小狗叼着飞盘回来",
        anchor,
        previous_frame_ref="scene_0001_last.png",
    )

    assert "scene_0001_last.png" in prompt


def test_quality_gate_rejects_deformation():
    result = evaluate_quality(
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

    assert result.passed is False
    assert result.score == 5
    assert "deformation_free" in result.failed_dimensions


def test_quality_gate_accepts_clean_case():
    result = evaluate_quality(
        "dog_park",
        {dimension: 1 for dimension in (
            "subject_consistency",
            "action_reasonableness",
            "motion_naturalness",
            "deformation_free",
            "text_free",
            "scene_transition",
        )},
    )

    assert result.passed is True
    assert result.score == 6
