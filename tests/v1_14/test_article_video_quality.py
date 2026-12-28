import json
from pathlib import Path

from creative_agent.contracts import CreativeRequest
from creative_agent.workflow.runner import CreativeWorkflow


def load_cases():
    path = Path(
        "data/benchmark/article_video/"
        "article_video_cases.jsonl"
    )

    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def test_article_video_dataset_has_20_cases():
    assert len(load_cases()) == 20


def test_article_video_scene_count_and_duration():
    workflow = CreativeWorkflow()

    for row in load_cases():
        request = CreativeRequest(
            request_id=row["id"],
            user_request="将文章制作成结构化短视频",
            article_text=row["article_text"],
            output_type="article_to_video",
            duration_sec=row["duration_sec"],
        )

        result = workflow.run_request(request)

        assert result.status == "SUCCEEDED"
        assert len(result.plan.scenes) == row[
            "expected_scene_count"
        ]

        total_duration = round(
            sum(
                scene.duration_sec
                for scene in result.plan.scenes
            ),
            3,
        )

        assert total_duration == round(
            row["duration_sec"],
            3,
        )


def test_article_video_prompts_are_nonempty():
    workflow = CreativeWorkflow()

    for row in load_cases():
        request = CreativeRequest(
            request_id=row["id"],
            user_request="将文章制作成结构化短视频",
            article_text=row["article_text"],
            output_type="article_to_video",
            duration_sec=row["duration_sec"],
        )

        result = workflow.run_request(request)

        assert all(
            scene.visual_prompt.strip()
            for scene in result.plan.scenes
        )


def test_article_video_is_explicitly_mocked():
    workflow = CreativeWorkflow()
    row = load_cases()[0]

    request = CreativeRequest(
        request_id=row["id"],
        user_request="将文章制作成结构化短视频",
        article_text=row["article_text"],
        output_type="article_to_video",
        duration_sec=row["duration_sec"],
    )

    result = workflow.run_request(request)

    assert result.artifacts
    assert (
        result.artifacts[0].metadata["real_generation"]
        is False
    )
