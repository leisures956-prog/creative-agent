from __future__ import annotations

import json

from creative_agent.providers.generation import (
    GenerationRequest,
    MockImageGenerator,
    MockVideoGenerator,
)


def main() -> None:
    image_request = GenerationRequest(
        prompt="根据参考图生成宠物生活海报",
        output_type="image",
        aspect_ratio="16:9",
    )

    video_request = GenerationRequest(
        prompt="让图片中的宠物自然移动",
        output_type="video",
        image_ref="runtime/input/cat.jpg",
        aspect_ratio="16:9",
        duration_sec=5,
    )

    image_artifact = MockImageGenerator().generate(
        image_request
    )

    video_artifact = MockVideoGenerator().generate(
        video_request
    )

    payload = {
        "ok": (
            image_artifact.real_generation is False
            and video_artifact.real_generation is False
            and video_artifact.duration_sec == 5
        ),
        "version": "v1.15",
        "mode": "provider_interface_mock",
        "artifacts": [
            image_artifact.model_dump(),
            video_artifact.model_dump(),
        ],
    }

    print(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
