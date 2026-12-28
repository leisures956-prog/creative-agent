from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows[:limit] if limit else rows


def extract_json(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def score_prediction(prediction: dict[str, Any] | None, expected: dict[str, Any]) -> dict[str, bool]:
    if prediction is None:
        return {
            "json_valid": False,
            "type_correct": False,
            "tool_name_correct": False,
            "arguments_exact": False,
            "response_exact": False,
            "target_exact": False,
        }

    type_correct = prediction.get("type") == expected.get("type")
    is_tool = expected.get("type") == "tool_call"
    tool_name_correct = is_tool and prediction.get("name") == expected.get("name")
    arguments_exact = is_tool and prediction.get("arguments") == expected.get("arguments")
    response_exact = (
        not is_tool
        and str(prediction.get("content", "")).strip() == str(expected.get("content", "")).strip()
    )
    target_exact = type_correct and (arguments_exact if is_tool else response_exact)
    return {
        "json_valid": True,
        "type_correct": type_correct,
        "tool_name_correct": tool_name_correct,
        "arguments_exact": arguments_exact,
        "response_exact": response_exact,
        "target_exact": target_exact,
    }


def mean_score(rows: list[dict[str, Any]], key: str) -> float | None:
    if not rows:
        return None
    return sum(bool(row["scores"].get(key)) for row in rows) / len(rows)


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tool_rows = [row for row in rows if row["target_type"] == "tool_call"]
    response_rows = [row for row in rows if row["target_type"] == "response"]
    metrics = {
        "cases": len(rows),
        "json_valid_rate": mean_score(rows, "json_valid"),
        "type_accuracy": mean_score(rows, "type_correct"),
        "target_exact_rate": mean_score(rows, "target_exact"),
        "tool_cases": len(tool_rows),
        "tool_name_accuracy": mean_score(tool_rows, "tool_name_correct"),
        "arguments_exact_rate": mean_score(tool_rows, "arguments_exact"),
        "response_cases": len(response_rows),
        "response_exact_rate": mean_score(response_rows, "response_exact"),
    }
    by_task = {}
    for task_type in sorted({row["task_type"] for row in rows}):
        task_rows = [row for row in rows if row["task_type"] == task_type]
        task_tools = [row for row in task_rows if row["target_type"] == "tool_call"]
        task_responses = [row for row in task_rows if row["target_type"] == "response"]
        by_task[task_type] = {
            "cases": len(task_rows),
            "json_valid_rate": mean_score(task_rows, "json_valid"),
            "type_accuracy": mean_score(task_rows, "type_correct"),
            "target_exact_rate": mean_score(task_rows, "target_exact"),
            "tool_name_accuracy": mean_score(task_tools, "tool_name_correct"),
            "arguments_exact_rate": mean_score(task_tools, "arguments_exact"),
            "response_exact_rate": mean_score(task_responses, "response_exact"),
        }
    metrics["by_task_type"] = by_task
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data/sft/causal_v2_1/test/causal_samples.jsonl",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for policy evaluation")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, str(args.adapter_path))
    model.eval().to("cuda")

    rows = load_rows(args.data, args.max_samples)
    output_rows = []
    for row in rows:
        encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[0, encoded["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        prediction = extract_json(text)
        expected = row["completion_json"]
        scores = score_prediction(prediction, expected)
        output_rows.append(
            {
                "id": row["id"],
                "task_type": row["task_type"],
                "target_type": row["target_type"],
                "expected": expected,
                "prediction_text": text,
                "prediction": prediction,
                "scores": scores,
            }
        )

    metrics = aggregate_metrics(output_rows)
    report = {
        "model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "data": str(args.data),
        "cases": len(rows),
        "metrics": metrics,
        "rows": output_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cases": len(rows), "metrics": metrics, "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
