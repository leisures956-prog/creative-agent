from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/sft/policy_v2_1"


def validate_sample(sample: dict) -> list[str]:
    errors = []
    messages = sample.get("messages")
    context = sample.get("context")
    target = sample.get("target")

    if not isinstance(messages, list) or not messages:
        errors.append("messages must be a non-empty list")
    if not isinstance(context, list):
        errors.append("context must be a list")
    if not isinstance(target, dict):
        errors.append("target must be an object")
    if isinstance(target, dict):
        if target.get("role") != "assistant":
            errors.append("target role must be assistant")
        has_call = bool(target.get("tool_calls"))
        has_response = bool(str(target.get("content", "")).strip())
        if has_call == has_response and not has_call:
            errors.append("target must contain a tool call or response content")
        expected_type = "tool_call" if has_call else "response"
        if sample.get("target_type") != expected_type:
            errors.append(
                f"target_type mismatch: {sample.get('target_type')!r} != {expected_type!r}"
            )
    if isinstance(messages, list) and isinstance(context, list) and isinstance(target, dict):
        if messages != context + [target]:
            errors.append("messages must equal context + target")
        if messages[-1] != target:
            errors.append("target must be the final message")
        if any(message.get("role") == "tool" for message in [target]):
            errors.append("tool output cannot be the target")

    if not sample.get("source_id"):
        errors.append("missing source_id")
    if sample.get("split") not in {"train", "dev", "test"}:
        errors.append("invalid split")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/v2.0/sft_policy_validation_v2_1.json")
    args = parser.parse_args()

    errors_by_id = {}
    counts = Counter()
    ids = []
    total = 0
    for split in ("train", "dev", "test"):
        path = args.input_dir / split / "policy_samples.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total += 1
            sample = json.loads(line)
            sample_id = str(sample.get("id", ""))
            ids.append(sample_id)
            counts[f"{split}:{sample.get('target_type', 'unknown')}"] += 1
            errors = validate_sample(sample)
            if errors:
                errors_by_id[sample_id] = errors

    duplicate_ids = total - len(set(ids))
    report = {
        "total": total,
        "passed": total - len(errors_by_id),
        "failed": len(errors_by_id),
        "duplicate_ids": duplicate_ids,
        "counts": dict(sorted(counts.items())),
        "errors": errors_by_id,
        "note": "Tool outputs are context; only assistant actions and final responses are supervised targets.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
