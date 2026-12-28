from pathlib import Path
from collections import Counter
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/benchmark/video_quality"
RESULT = ROOT / "results/v1.31"

SOURCE = DATA / "video_quality_v1.jsonl"
OUTPUT = DATA / "video_quality_v1_labeled.jsonl"

DIMS = [
    "subject_consistency",
    "action_reasonableness",
    "motion_naturalness",
    "deformation_free",
    "text_free",
    "scene_transition",
    "instruction_following",
]


def read_text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def main():
    rows = [
        json.loads(line)
        for line in SOURCE.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    index = {}

    for row in rows:
        for alias in row["aliases"]:
            if alias in index:
                raise ValueError(f"duplicate alias: {alias}")
            index[alias] = row

        row["human_scores"]["instruction_following"] = None
        row["review_sources"] = []
        row["acceptance_status"] = "unreviewed"

        row["not_applicable"] = (
            []
            if row["video_type"] == "assembled_video"
            else ["scene_transition"]
        )

    def get_row(path):
        if path not in index:
            raise ValueError(f"missing video: {path}")
        return index[path]

    def assign(row, scores, source):
        for key, value in scores.items():
            old = row["human_scores"].get(key)

            if old is not None and old != value:
                raise ValueError(
                    f"conflicting label: {row['video_id']} {key}"
                )

            row["human_scores"][key] = value

        if source not in row["review_sources"]:
            row["review_sources"].append(source)

    # v1.15
    source = "results/v1.15/wan_i2v_quality_review.md"
    text = read_text(source)

    row = get_row(
        "results/v1.15/wan_i2v_flashattn_smoke.mp4"
    )

    scores = {}

    if "主体保持：通过" in text:
        scores["subject_consistency"] = 1

    if "明显闪烁或形变：未发现" in text:
        scores["deformation_free"] = 1

    if "新增文字：未发现" in text:
        scores["text_free"] = 1

    assign(row, scores, source)

    if "画面质量：通过" in text:
        row["human_accepted"] = True
        row["acceptance_status"] = "accepted"

    # v1.23
    source = "results/v1.23/v1_23_manual_quality_review.md"
    text = read_text(source)

    expected_cases = {
        "cats_story",
        "dog_park",
        "cafe_story",
    }

    found = set()

    for line in text.splitlines():
        if not line.startswith("|"):
            continue

        cells = [
            x.strip()
            for x in line.strip("|").split("|")
        ]

        if cells[0] not in expected_cases:
            continue

        case_id = cells[0]
        values = [int(x) for x in cells[1:7]]

        if len(values) != 6 or not all(
            x in (0, 1) for x in values
        ):
            raise ValueError(f"invalid scores: {case_id}")

        if sum(values) != int(cells[7]):
            raise ValueError(f"wrong total: {case_id}")

        row = get_row(
            f"results/v1.23/assembled/{case_id}.mp4"
        )

        assign(row, dict(zip(DIMS[:6], values)), source)

        row["content_group_id"] = case_id

        row["legacy_gate_passed"] = all(values)

        found.add(case_id)

    if found != expected_cases:
        raise ValueError("incomplete v1.23 review")

    # v1.22 duplicate review cross-check
    source = "results/v1.22/v1_21_manual_quality_review.md"

    row = get_row(
        "results/v1.21/article_video_assembled.mp4"
    )

    labels = {
        "主体一致性": "subject_consistency",
        "动作合理性": "action_reasonableness",
        "运动自然性": "motion_naturalness",
        "无明显形变": "deformation_free",
        "无文字乱码": "text_free",
        "场景切换质量": "scene_transition",
    }

    scores = {}

    for line in read_text(source).splitlines():
        if not line.startswith("|"):
            continue

        cells = [
            x.strip()
            for x in line.strip("|").split("|")
        ]

        if cells[0] in labels:
            if cells[1] not in ("0", "1"):
                raise ValueError("invalid v1.22 label")

            scores[labels[cells[0]]] = int(cells[1])

    if len(scores) != 6:
        raise ValueError("incomplete v1.22 review")

    assign(row, scores, source)

    # v1.25
    source = "results/v1.25/v1_25_acceptance.json"
    review = json.loads(read_text(source))

    row = get_row(review["source_artifact"])

    if review["status"] == "conditional_pass":
        row["acceptance_status"] = "conditional_pass"
        row["review_note"] = review["known_limitation"]

        if "手指结构异常" in review["known_limitation"]:
            assign(
                row,
                {"deformation_free": 0},
                source,
            )

    # v1.30
    source = "results/v1.30/manual_quality_review.md"

    for line in read_text(source).splitlines():
        if not line.startswith("|"):
            continue

        cells = [
            x.strip()
            for x in line.strip("|").split("|")
        ]

        if cells[0] not in {
            "original",
            "fallback_hand_free",
        }:
            continue

        row = get_row(
            f"results/v1.30/videos/{cells[0]}.mp4"
        )

        if cells[6] == "不通过":
            row["human_accepted"] = False
            row["acceptance_status"] = "rejected"
            row["review_note"] = cells[7]
            row["review_sources"].append(source)

    # 已确认的同源猫咪故事分组
    for row in rows:
        aliases = row["aliases"]

        if any(
            p.startswith((
                "results/v1.21/",
                "results/v1.24/",
                "results/v1.30/",
            ))
            for p in aliases
        ):
            row["content_group_id"] = "cats_story"

        applicable = [
            key for key in DIMS
            if key not in row["not_applicable"]
        ]

        labeled = [
            key for key in applicable
            if row["human_scores"][key] is not None
        ]

        if len(labeled) == len(applicable):
            row["annotation_status"] = "complete"
        elif row["review_sources"]:
            row["annotation_status"] = "partial"
        else:
            row["annotation_status"] = "pending"

    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate video hash")

    summary = {
        "version": "v1.31",
        "total": len(rows),
        "with_review_evidence": sum(
            bool(r["review_sources"]) for r in rows
        ),
        "annotation_status": dict(
            Counter(
                r["annotation_status"] for r in rows
            )
        ),
        "dimension_label_counts": {
            key: sum(
                r["human_scores"][key] is not None
                for r in rows
            )
            for key in DIMS
        },
        "grouped": sum(
            r["content_group_id"] is not None
            for r in rows
        ),
        "ungrouped": sum(
            r["content_group_id"] is None
            for r in rows
        ),
        "gpu_used": False,
    }

    OUTPUT.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )

    report = RESULT / "human_label_import_summary.json"

    report.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("dataset:", OUTPUT)
    print("report:", report)


if __name__ == "__main__":
    main()
