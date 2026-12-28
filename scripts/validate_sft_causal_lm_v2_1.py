from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/sft/causal_v2_1"


def validate_row(row: dict) -> list[str]:
    errors = []
    if not row.get("id"):
        errors.append("missing id")
    if not row.get("prompt", "").strip():
        errors.append("empty prompt")
    if not row.get("completion", "").strip():
        errors.append("empty completion")
    if row.get("target_type") not in {"tool_call", "response"}:
        errors.append("invalid target_type")

    completion = row.get("completion_json")
    if not isinstance(completion, dict):
        errors.append("completion_json must be an object")
    else:
        if completion.get("type") != row.get("target_type"):
            errors.append("completion type mismatch")
        if row.get("target_type") == "tool_call":
            if not completion.get("name"):
                errors.append("tool target missing name")
            if not isinstance(completion.get("arguments"), dict):
                errors.append("tool target arguments must be an object")
        elif not str(completion.get("content", "")).strip():
            errors.append("response target missing content")

    if "[ASSISTANT]\n" not in row.get("prompt", ""):
        errors.append("prompt missing assistant generation marker")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/v2.0/sft_causal_validation_v2_1.json")
    args = parser.parse_args()

    errors_by_id = {}
    counts = Counter()
    ids = []
    total = 0
    for split in ("train", "dev", "test"):
        path = args.input_dir / split / "causal_samples.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            row_id = str(row.get("id", ""))
            ids.append(row_id)
            counts[f"{split}:{row.get('target_type', 'unknown')}"] += 1
            errors = validate_row(row)
            if errors:
                errors_by_id[row_id] = errors

    report = {
        "total": total,
        "passed": total - len(errors_by_id),
        "failed": len(errors_by_id),
        "duplicate_ids": total - len(set(ids)),
        "counts": dict(sorted(counts.items())),
        "errors": errors_by_id,
        "note": "Causal data keeps prompt and completion separate for prompt-loss masking.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
