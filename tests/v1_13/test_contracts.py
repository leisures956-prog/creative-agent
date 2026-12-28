import pytest
from pydantic import ValidationError

from creative_agent.contracts import CreativeRequest
from creative_agent.workflow.planner import CreativePlanner


def test_poster_plan_without_hardcoded_demo_text():
    request = CreativeRequest(
        user_request="根据参考图生成一张宠物海报",
        image_refs=["data/cat.jpg"],
        output_type="poster",
    )

    plan = CreativePlanner().plan(request)

    assert plan.steps == [
        "analyze_image",
        "optimize_prompt",
        "generate_image",
        "quality_check",
    ]

    serialized = str(plan.model_dump())
    assert "Neon Café" not in serialized
    assert "紫蓝色" not in serialized


def test_image_to_video_requires_image_ref():
    with pytest.raises(ValidationError):
        CreativeRequest(
            user_request="把图片制作成 5 秒视频",
            output_type="image_to_video",
        )


def test_image_to_video_plan():
    request = CreativeRequest(
        user_request="把这张图制作成 5 秒视频",
        image_refs=["data/cat.jpg"],
        output_type="image_to_video",
        duration_sec=5,
    )

    plan = CreativePlanner().plan(request)

    assert "image_to_video" in plan.steps
    assert plan.requires_video_generation is True
    assert plan.requires_image_analysis is True


def test_article_to_video_requires_article():
    with pytest.raises(ValidationError):
        CreativeRequest(
            user_request="把文章制作成视频",
            output_type="article_to_video",
        )


def test_article_to_video_generates_scenes():
    request = CreativeRequest(
        user_request="把文章制作成 6 秒视频",
        article_text="第一段内容。第二段内容。第三段内容。",
        output_type="article_to_video",
        duration_sec=6,
    )

    plan = CreativePlanner().plan(request)

    assert "parse_article" in plan.steps
    assert "plan_storyboard" in plan.steps
    assert "image_to_video" in plan.steps
    assert len(plan.scenes) == 3


def test_scene_duration_matches_request():
    request = CreativeRequest(
        user_request="制作文章视频",
        article_text="第一段。第二段。第三段。",
        output_type="article_to_video",
        duration_sec=9,
    )

    plan = CreativePlanner().plan(request)
    total = sum(scene.duration_sec for scene in plan.scenes)

    assert round(total, 3) == 9


def test_runtime_image_ref_is_preserved():
    image_ref = "runtime/input/cat.jpg"

    request = CreativeRequest(
        user_request="生成宠物海报",
        image_refs=[image_ref],
        output_type="poster",
    )

    plan = CreativePlanner().plan(request)

    assert request.image_refs == [image_ref]
    assert plan.requires_image_analysis is True
