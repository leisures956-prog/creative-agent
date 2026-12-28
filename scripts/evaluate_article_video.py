from __future__ import annotations

import argparse
import json
from pathlib import Path

from creative_agent.contracts import CreativeRequest
from creative_agent.workflow.runner import CreativeWorkflow


def load_jsonl(path: Path) -> list[dict]:
    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return rows


def evaluate_case(
    row: dict,
    workflow: CreativeWorkflow,
) -> dict:
    request = CreativeRequest(
        request_id=row["id"],
        user_request=(
            "将文章制作成结构化短视频"
        ),
        article_text=row["article_text"],
        output_type="article_to_video",
        duration_sec=row["duration_sec"],
        constraints=row.get("constraints", {}),
    )

    result = workflow.run_request(request)
    plan = result.plan
    scenes = plan.scenes

    total_duration = round(
        sum(scene.duration_sec for scene in scenes),
        3,
    )

    scene_text = " ".join(
        " ".join(
            [
                scene.narration,
                scene.caption,
                scene.visual_prompt,
            ]
        )
        for scene in scenes
    )

    required_entities = row.get(
        "required_entities",
        [],
    )

    entity_coverage = all(
        entity in scene_text
        for entity in required_entities
    )

    visual_prompt_nonempty = all(
        bool(scene.visual_prompt.strip())
        for scene in scenes
    )

    trace_tool_names = {
        event.tool_name
        for event in result.tool_trace
    }

    trace_covers_plan = all(
        step in trace_tool_names
        for step in plan.steps
    )

    return {
        "id": row["id"],
        "status": result.status,
        "scene_count": len(scenes),
        "expected_scene_count": row[
            "expected_scene_count"
        ],
        "scene_count_exact": (
            len(scenes)
            == row["expected_scene_count"]
        ),
        "duration_sec": total_duration,
        "expected_duration_sec": row[
            "duration_sec"
        ],
        "duration_exact": (
            total_duration
            == round(row["duration_sec"], 3)
        ),
        "entity_coverage": entity_coverage,
        "visual_prompt_nonempty": (
            visual_prompt_nonempty
        ),
        "trace_covers_plan": trace_covers_plan,
        "real_generation": any(
            artifact.metadata.get(
                "real_generation",
                False,
            )
            for artifact in result.artifacts
        ),
    }


def rate(rows: list[dict], field: str) -> float:
    if not rows:
        return 0.0

    return round(
        sum(bool(row[field]) for row in rows)
        / len(rows),
        4,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=(
            "data/benchmark/article_video/"
            "article_video_cases.jsonl"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "results/v1.14/"
            "article_video_eval.json"
        ),
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cases = load_jsonl(input_path)
    workflow = CreativeWorkflow()

    rows = [
        evaluate_case(case, workflow)
        for case in cases
    ]

    report = {
        "source": str(input_path),
        "cases": len(rows),
        "metrics": {
            "workflow_success_rate": rate(
                rows,
                "status",
            )
            if False
            else round(
                sum(
                    row["status"] == "SUCCEEDED"
                    for row in rows
                )
                / len(rows),
                4,
            ),
            "scene_count_exact_rate": rate(
                rows,
                "scene_count_exact",
            ),
            "duration_exact_rate": rate(
                rows,
                "duration_exact",
            ),
            "entity_coverage_rate": rate(
                rows,
                "entity_coverage",
            ),
            "visual_prompt_nonempty_rate": rate(
                rows,
                "visual_prompt_nonempty",
            ),
            "trace_plan_coverage_rate": rate(
                rows,
                "trace_covers_plan",
            ),
            "real_generation_cases": sum(
                row["real_generation"]
                for row in rows
            ),
        },
        "rows": rows,
        "note": (
            "Structural workflow evaluation only. "
            "It does not measure visual quality and "
            "does not represent real video generation."
        ),
    }

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
