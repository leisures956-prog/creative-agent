from creative_agent.article_video.scene_planner import (
    build_article_video_plan,
    validate_article_video_plan,
)


def test_scene_split_and_duration():
    plan = build_article_video_plan(
        "猫咪在沙发上休息。主人为它准备食物。猫咪在阳光下玩耍。",
        duration_sec=6,
        required_entities=["猫咪", "沙发"],
    )

    assert len(plan.scenes) == 3
    assert sum(scene.duration_sec for scene in plan.scenes) == 6

    report = validate_article_video_plan(plan, expected_scene_count=3)
    assert report["valid"] is True
    assert report["required_entity_recall"] == 1.0


def test_empty_article_is_rejected():
    try:
        build_article_video_plan("", duration_sec=6)
    except ValueError as exc:
        assert "article_text" in str(exc)
    else:
        raise AssertionError("empty article should fail")
