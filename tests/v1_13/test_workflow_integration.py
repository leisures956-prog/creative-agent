from __future__ import annotations

from creative_agent.contracts import (
    CreativeRequest,
    CreativeResult,
)
from creative_agent.workflow.runner import CreativeWorkflow


def _run(request: CreativeRequest) -> CreativeResult:
    workflow = CreativeWorkflow()
    result = workflow.run_request(request)

    if isinstance(result, CreativeResult):
        return result

    return CreativeResult.model_validate(result)


def _field(item, name: str):
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def test_poster_request_executes_workflow():
    request = CreativeRequest(
        request_id="integration_poster_001",
        user_request="根据参考图生成一张宠物海报",
        image_refs=["runtime/input/cat.jpg"],
        output_type="poster",
    )

    result = _run(request)

    assert result.status == "SUCCEEDED"
    assert result.plan.steps == [
        "analyze_image",
        "optimize_prompt",
        "generate_image",
        "quality_check",
    ]
    assert result.quality_report.passed is True
    assert len(result.tool_trace) >= 2

    tool_names = [
        _field(event, "tool_name")
        for event in result.tool_trace
    ]

    assert "analyze_image" in tool_names
    assert "generate_image" in tool_names


def test_runtime_image_ref_is_preserved():
    runtime_ref = "runtime/input/cat.jpg"

    request = CreativeRequest(
        request_id="integration_image_ref_001",
        user_request="根据参考图生成海报",
        image_refs=[runtime_ref],
        output_type="poster",
    )

    result = _run(request)

    image_refs = []

    for event in result.tool_trace:
        event_input = _field(event, "input") or {}
        event_output = _field(event, "output") or {}

        if "image_ref" in event_input:
            image_refs.append(event_input["image_ref"])

        if "image_ref" in event_output:
            image_refs.append(event_output["image_ref"])

    assert runtime_ref in image_refs


def test_article_to_video_executes_mock_workflow():
    request = CreativeRequest(
        request_id="integration_article_video_001",
        user_request="把文章制作成 6 秒视频",
        article_text=(
            "猫咪在沙发上休息。"
            "主人为它准备了食物。"
            "猫咪在阳光下玩耍。"
        ),
        output_type="article_to_video",
        duration_sec=6,
    )

    result = _run(request)

    assert result.status == "SUCCEEDED"
    assert result.quality_report.passed is True
    assert len(result.plan.scenes) == 3
    assert "plan_storyboard" in result.plan.steps
    assert "image_to_video" in result.plan.steps

    total_duration = sum(
        scene.duration_sec
        for scene in result.plan.scenes
    )

    assert round(total_duration, 3) == 6
    assert len(result.tool_trace) >= 3

    assert result.artifacts
    assert result.artifacts[0].metadata["real_generation"] is False
def test_generation_prompt_is_dynamic():
    request = CreativeRequest(
        request_id="integration_dynamic_prompt_001",
        user_request="根据参考图生成一张宠物生活海报",
        image_refs=["runtime/input/cat.jpg"],
        output_type="poster",
    )

    result = _run(request)

    generate_events = [
        event
        for event in result.tool_trace
        if _field(event, "tool_name") == "generate_image"
    ]

    assert generate_events

    prompt = _field(
        generate_events[-1],
        "input",
    ).get("prompt", "")

    assert request.user_request in prompt
    assert "Neon Café" not in prompt
    assert "紫蓝色赛博朋克海报" not in prompt
