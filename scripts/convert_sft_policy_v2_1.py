from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/sft/v2_1"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/sft/policy_v2_1"


def is_target_assistant(message: dict) -> bool:
    return message.get("role") == "assistant" and (
        bool(message.get("tool_calls")) or bool(str(message.get("content", "")).strip())
    )


def target_type(message: dict) -> str:
    return "tool_call" if message.get("tool_calls") else "response"


def convert_record(record: dict, split: str) -> list[dict]:
    messages = record.get("messages", [])
    samples = []
    for index, message in enumerate(messages):
        if not is_target_assistant(message):
            continue
        context = deepcopy(messages[:index])
        target = deepcopy(message)
        sample_id = f"{record.get('id', 'unknown')}_step_{len(samples):02d}"
        samples.append(
            {
                "id": sample_id,
                "source_id": record.get("id"),
                "split": split,
                "task_type": record.get("task_type"),
                "step_index": index,
                "target_type": target_type(target),
                "final_state": record.get("final_state"),
                "constraints": deepcopy(record.get("constraints", {})),
                "context": context,
                "target": target,
                "messages": context + [target],
            }
        )
    return samples


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--filename", default="creative_tool_traces_v2_1.jsonl")
    args = parser.parse_args()

    all_counts = Counter()
    all_samples = 0
    source_records = 0
    for split in ("train", "dev", "test"):
        input_path = args.input_dir / split / args.filename
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        records = load_jsonl(input_path)
        source_records += len(records)
        samples = [sample for record in records for sample in convert_record(record, split)]
        output_path = args.output_dir / split / "policy_samples.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples),
            encoding="utf-8",
        )
        all_counts[split] = len(samples)
        all_counts.update(f"{split}:{sample['target_type']}" for sample in samples)
        all_samples += len(samples)

    report = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "source_records": source_records,
        "policy_samples": all_samples,
        "split_sample_counts": {
            split: all_counts[split] for split in ("train", "dev", "test")
        },
        "target_type_counts": {
            key: value for key, value in sorted(all_counts.items()) if ":" in key
        },
        "note": "Each sample supervises one assistant tool call or final response; tool outputs remain context only.",
    }
    report_path = PROJECT_ROOT / "results/v2.0/sft_policy_conversion_v2_1.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
