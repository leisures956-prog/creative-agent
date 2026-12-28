import pytest
from pydantic import ValidationError

from creative_agent.providers.generation import (
    GenerationError,
    GenerationRequest,
    LocalImageGenerator,
    LocalVideoGenerator,
    MockImageGenerator,
    MockVideoGenerator,
)


def test_mock_image_generation():
    request = GenerationRequest(
        prompt="一张自然风格的宠物海报",
        output_type="image",
        aspect_ratio="16:9",
    )

    artifact = MockImageGenerator().generate(request)

    assert artifact.artifact_type == "image"
    assert artifact.real_generation is False
    assert artifact.provider == (
        "deterministic_mock_image"
    )
    assert artifact.width == 1024
    assert artifact.height == 576


def test_mock_video_generation():
    request = GenerationRequest(
        prompt="让宠物在画面中自然移动",
        output_type="video",
        image_ref="runtime/input/cat.jpg",
        aspect_ratio="16:9",
        duration_sec=5,
    )

    artifact = MockVideoGenerator().generate(request)

    assert artifact.artifact_type == "video"
    assert artifact.real_generation is False
    assert artifact.duration_sec == 5
    assert artifact.metadata["source_image_ref"] == (
        "runtime/input/cat.jpg"
    )


def test_video_requires_runtime_image():
    with pytest.raises(ValidationError):
        GenerationRequest(
            prompt="生成视频",
            output_type="video",
            duration_sec=5,
        )


def test_video_requires_duration():
    with pytest.raises(ValidationError):
        GenerationRequest(
            prompt="生成视频",
            output_type="video",
            image_ref="input.jpg",
        )


def test_unconfigured_local_providers_fail_explicitly():
    image_request = GenerationRequest(
        prompt="测试图片",
        output_type="image",
    )

    video_request = GenerationRequest(
        prompt="测试视频",
        output_type="video",
        image_ref="input.jpg",
        duration_sec=5,
    )

    with pytest.raises(
        GenerationError,
        match="not configured",
    ):
        LocalImageGenerator().generate(
            image_request
        )

    with pytest.raises(
        GenerationError,
        match="not configured",
    ):
        LocalVideoGenerator().generate(
            video_request
        )
