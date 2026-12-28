from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def request_text(record: dict) -> str:
    messages = record.get("messages", [])
    for message in messages:
        if message.get("role") == "user":
            return str(message.get("content", "")).strip()
    return ""


def stable_order(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def assign_groups(groups: list[tuple[str, list[dict]]]) -> dict[str, list[dict]]:
    """Assign whole request groups to splits, preventing request leakage."""

    ordered = sorted(groups, key=lambda item: stable_order(item[0]))
    total = len(ordered)
    if total == 1:
        train_groups, dev_groups, test_groups = ordered, [], []
    elif total == 2:
        train_groups, dev_groups, test_groups = ordered[:1], ordered[1:], []
    else:
        train_count = max(1, int(round(total * 0.70)))
        dev_count = max(1, int(round(total * 0.15)))
        if train_count + dev_count >= total:
            dev_count = max(1, total - train_count - 1)
        train_groups = ordered[:train_count]
        dev_groups = ordered[train_count : train_count + dev_count]
        test_groups = ordered[train_count + dev_count :]

    output = {"train": [], "dev": [], "test": []}
    for split, values in (("train", train_groups), ("dev", dev_groups), ("test", test_groups)):
        for _, records in values:
            output[split].extend(records)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v1.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/sft",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "results/v2.0/sft_split_v1.json",
    )
    parser.add_argument(
        "--filename",
        default="creative_tool_traces_v1.jsonl",
        help="Output filename inside each split directory.",
    )
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    grouped = defaultdict(list)
    for record in records:
        key = (str(record.get("task_type", "unknown")), request_text(record))
        grouped[key].append(record)

    grouped_by_task = defaultdict(list)
    for (task_type, request), records_for_request in grouped.items():
        grouped_by_task[task_type].append((request, records_for_request))

    split_records = {"train": [], "dev": [], "test": []}
    for task_groups in grouped_by_task.values():
        result = assign_groups(task_groups)
        for split, values in result.items():
            for record in values:
                enriched = dict(record)
                enriched["split"] = split
                split_records[split].append(enriched)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, values in split_records.items():
        values.sort(key=lambda record: str(record["id"]))
        output = args.output_dir / split / args.filename
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values),
            encoding="utf-8",
        )

    report = {
        "total": len(records),
        "unique_task_request_groups": len(grouped),
        "split_counts": {split: len(values) for split, values in split_records.items()},
        "task_counts": {
            split: dict(Counter(record["task_type"] for record in values))
            for split, values in split_records.items()
        },
        "unique_requests_by_split": {
            split: len({request_text(record) for record in values})
            for split, values in split_records.items()
        },
        "note": "Identical task-type/request groups are kept in one split to reduce leakage.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
