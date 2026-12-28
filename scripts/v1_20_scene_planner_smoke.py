from __future__ import annotations

import json
from pathlib import Path

from creative_agent.article_video.scene_planner import (
    build_article_video_plan,
    validate_article_video_plan,
)


def main():
    project = Path(__file__).resolve().parents[1]
    input_path = project / "data/benchmark/article_video/article_video_cases.jsonl"
    output_path = project / "results/v1.20/article_video_planner_eval.json"

    rows = []

    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        case = json.loads(line)

        plan = build_article_video_plan(
            article_text=case["article_text"],
            duration_sec=int(case["duration_sec"]),
            required_entities=case.get("required_entities", []),
            language=case.get("constraints", {}).get(
                "language",
                "zh-CN",
            ),
        )

        validation = validate_article_video_plan(
            plan,
            expected_scene_count=case.get("expected_scene_count"),
        )

        rows.append(
            {
                "id": case["id"],
                "ok": validation["valid"],
                "validation": validation,
                "plan": plan.to_dict(),
            }
        )

    total = len(rows)
    passed = sum(row["ok"] for row in rows)

    report = {
        "version": "v1.20",
        "cases": total,
        "passed": passed,
        "valid_rate": passed / total if total else 0.0,
        "rows": rows,
        "note": (
            "Deterministic article-to-scene planning only; "
            "no GPU generation was used."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("saved:", output_path)


if __name__ == "__main__":
    main()
