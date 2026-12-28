from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/sft/policy_v2_1"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/sft/causal_v2_1"


def compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render_message(message: dict) -> str:
    role = message.get("role")
    if role == "system":
        return f"[SYSTEM]\n{message.get('content', '')}"
    if role == "user":
        return f"[USER]\n{message.get('content', '')}"
    if role == "tool":
        name = message.get("name", "unknown_tool")
        return f"[TOOL_RESULT name={name}]\n{message.get('content', '')}"
    if role == "assistant" and message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"]:
            function = call.get("function", {})
            try:
                arguments = json.loads(function.get("arguments", "{}"))
            except (TypeError, json.JSONDecodeError):
                arguments = {}
            calls.append(
                {
                    "name": function.get("name"),
                    "arguments": arguments,
                }
            )
        return f"[ASSISTANT_TOOL_CALL]\n{compact(calls)}"
    if role == "assistant":
        return f"[ASSISTANT]\n{message.get('content', '')}"
    return f"[{str(role).upper()}]\n{message.get('content', '')}"


def target_completion(target: dict) -> tuple[str, dict]:
    if target.get("tool_calls"):
        call = target["tool_calls"][0]
        function = call.get("function", {})
        try:
            arguments = json.loads(function.get("arguments", "{}"))
        except (TypeError, json.JSONDecodeError):
            arguments = {}
        payload = {
            "type": "tool_call",
            "name": function.get("name"),
            "arguments": arguments,
        }
        return compact(payload), payload

    payload = {
        "type": "response",
        "content": str(target.get("content", "")),
    }
    return compact(payload), payload


def convert_sample(sample: dict) -> dict:
    context = sample.get("context", [])
    target = sample.get("target", {})
    prompt_parts = [render_message(message) for message in context]
    prompt_parts.append("[ASSISTANT]\n")
    completion, completion_json = target_completion(target)
    return {
        "id": sample.get("id"),
        "source_id": sample.get("source_id"),
        "split": sample.get("split"),
        "task_type": sample.get("task_type"),
        "target_type": sample.get("target_type"),
        "step_index": sample.get("step_index"),
        "prompt": "\n\n".join(prompt_parts),
        "completion": completion,
        "completion_json": completion_json,
        "constraints": sample.get("constraints", {}),
    }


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
    args = parser.parse_args()

    report = {"input_dir": str(args.input_dir), "output_dir": str(args.output_dir), "splits": {}}
    for split in ("train", "dev", "test"):
        input_path = args.input_dir / split / "policy_samples.jsonl"
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        rows = [convert_sample(sample) for sample in load_jsonl(input_path)]
        output_path = args.output_dir / split / "causal_samples.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        report["splits"][split] = len(rows)

    report["total"] = sum(report["splits"].values())
    report["note"] = (
        "Prompt and completion are separated. A trainer must tokenize both and mask prompt tokens "
        "with labels=-100."
    )
    report_path = PROJECT_ROOT / "results/v2.0/sft_causal_prepare_v2_1.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
