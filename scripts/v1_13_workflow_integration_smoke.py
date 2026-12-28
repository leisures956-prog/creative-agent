from __future__ import annotations

import json

from creative_agent.contracts import CreativeRequest
from creative_agent.workflow.runner import CreativeWorkflow


def serialize_result(result):
    if hasattr(result, "model_dump"):
        return result.model_dump()

    return result


def main() -> None:
    workflow = CreativeWorkflow()

    poster_request = CreativeRequest(
        request_id="smoke_poster_001",
        user_request="根据参考图生成一张宠物海报",
        image_refs=["runtime/input/cat.jpg"],
        output_type="poster",
    )

    article_request = CreativeRequest(
        request_id="smoke_article_video_001",
        user_request="把文章制作成 6 秒视频",
        article_text=(
            "猫咪在沙发上休息。"
            "主人为它准备了食物。"
            "猫咪在阳光下玩耍。"
        ),
        output_type="article_to_video",
        duration_sec=6,
    )

    poster_result = workflow.run_request(poster_request)
    article_result = workflow.run_request(article_request)

    poster_result = serialize_result(poster_result)
    article_result = serialize_result(article_result)

    payload = {
        "ok": (
            poster_result["status"] == "SUCCEEDED"
            and article_result["status"] == "SUCCEEDED"
        ),
        "version": "v1.13.1",
        "mode": "workflow_integration_mock_generation",
        "cases": [
            {
                "request": poster_request.model_dump(),
                "result": poster_result,
            },
            {
                "request": article_request.model_dump(),
                "result": article_result,
            },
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
