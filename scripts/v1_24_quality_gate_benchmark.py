
from __future__ import annotations

import argparse
import json
from pathlib import Path

from creative_agent.article_video.v1_24.quality_gate import (
    evaluate_quality,
)

CASE_NAMES = {"cats_story", "dog_park", "cafe_story"}


def parse_review(path: Path) -> list[dict]:
    rows = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        if line.startswith("|---") or "案例" in line:
            continue

        parts = [item.strip() for item in line.strip("|").split("|")]

        if len(parts) < 8 or parts[0] not in CASE_NAMES:
            continue

        scores = [int(value) for value in parts[1:7]]

        rows.append(
            {
                "case_id": parts[0],
                "scores": {
                    "subject_consistency": scores[0],
                    "action_reasonableness": scores[1],
                    "motion_naturalness": scores[2],
                    "deformation_free": scores[3],
                    "text_free": scores[4],
                    "scene_transition": scores[5],
                },
                "manual_total": int(parts[7]),
            }
        )

    if not rows:
        raise RuntimeError(f"没有从评审文件读取到案例：{path}")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--review",
        default="results/v1.23/v1_23_manual_quality_review.md",
    )
    parser.add_argument(
        "--output",
        default="results/v1.24/v1_24_quality_gate_baseline.json",
    )
    args = parser.parse_args()

    review_path = Path(args.review)
    output_path = Path(args.output)

    rows = parse_review(review_path)

    results = [
        evaluate_quality(
            case_id=row["case_id"],
            scores=row["scores"],
            source="v1.23_manual_review",
        ).to_dict()
        for row in rows
    ]

    passed = sum(item["passed"] for item in results)
    rubric_passed = sum(item["score"] for item in results)
    rubric_total = sum(item["total"] for item in results)

    summary = {
        "version": "v1.24",
        "baseline_version": "v1.23",
        "source_review": str(review_path),
        "cases": len(results),
        "passed_cases": passed,
        "failed_cases": len(results) - passed,
        "case_pass_rate": passed / len(results),
        "rubric_passed": rubric_passed,
        "rubric_total": rubric_total,
        "rubric_pass_rate": rubric_passed / rubric_total,
        "results": results,
        "note": (
            "Baseline quality gate from v1.23 manual review; "
            "no GPU generation was used."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", output_path)


if __name__ == "__main__":
    main()
