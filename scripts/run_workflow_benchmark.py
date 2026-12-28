from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.evaluation.workflow_benchmark import evaluate_workflow_result  # noqa: E402
from creative_agent.providers.qwen3vl import Qwen3VLImageAnalyzer  # noqa: E402
from creative_agent.tools.real_tools import Qwen3VLAnalyzeImageTool  # noqa: E402
from creative_agent.workflow.runner import CreativeWorkflow  # noqa: E402


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases:
        raise SystemExit(f"No workflow benchmark cases found in {path}")
    return cases


def resolve_image_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the real-VLM creative workflow")
    parser.add_argument(
        "--cases",
        default=os.environ.get(
            "WORKFLOW_BENCHMARK_CASES",
            str(PROJECT_ROOT / "data" / "benchmark" / "workflow_cases.jsonl"),
        ),
    )
    parser.add_argument("--max-cases", type=int, default=0)
    args = parser.parse_args()

    cases = load_cases(Path(args.cases))
    if args.max_cases > 0:
        cases = cases[: args.max_cases]

    model_path = os.environ.get("QWEN3VL_MODEL_PATH")
    if not model_path:
        raise SystemExit("Set QWEN3VL_MODEL_PATH before running this benchmark.")

    analyzer = Qwen3VLImageAnalyzer(model_path=model_path)
    load_started = time.perf_counter()
    analyzer._load()
    model_load_ms = (time.perf_counter() - load_started) * 1000

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for case in cases:
        case_id = str(case.get("id", case.get("image", "case")))
        image_path = resolve_image_path(str(case["image"]))
        started = time.perf_counter()
        row: dict[str, Any] = {
            "id": case_id,
            "image": str(image_path),
            "enable_video": bool(case.get("enable_video", False)),
        }
        try:
            workflow = CreativeWorkflow(
                max_retries=2,
                image_tool=Qwen3VLAnalyzeImageTool(analyzer),
                enable_prompt_optimization=True,
                enable_image_to_video=bool(case.get("enable_video", False)),
            )
            result = workflow.run(
                request=str(case["request"]),
                image_ref=str(image_path),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            row.update(evaluate_workflow_result(result, case))
            row.update({
                "elapsed_ms": round(elapsed_ms, 2),
                "artifact": result.get("artifact", {}),
                "video_artifact": result.get("video_artifact", {}),
            })
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000
            row.update({
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_ms": round(elapsed_ms, 2),
            })
        latencies.append(elapsed_ms)
        rows.append(row)

    count = len(rows)
    successful = [row for row in rows if row.get("ok")]
    video_rows = [row for row in rows if row.get("enable_video")]
    video_successful = [row for row in video_rows if row.get("video_ok")]
    result = {
        "cases": count,
        "model_path": model_path,
        "device": os.environ.get("QWEN3VL_DEVICE", "0"),
        "dtype": os.environ.get("QWEN3VL_DTYPE", "bfloat16"),
        "model_load_ms": round(model_load_ms, 2),
        "completion_rate": len(successful) / count if count else 0.0,
        "plan_accuracy": (
            sum(row.get("plan_match", False) for row in successful) / len(successful)
            if successful else 0.0
        ),
        "subject_keyword_recall": mean(
            [row["subject_keyword_recall"] for row in successful]
        ),
        "prompt_keyword_recall": mean(
            [row["prompt_keyword_recall"] for row in successful]
        ),
        "video_completion_rate": (
            len(video_successful) / len(video_rows) if video_rows else None
        ),
        "latency_ms": {
            "avg": round(mean(latencies), 2),
            "min": round(min(latencies), 2) if latencies else 0.0,
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "rows": rows,
        "metric_note": (
            "keyword recall is an auditable proxy, not a substitute for human semantic evaluation"
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

