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

from creative_agent.evaluation.vlm_benchmark import (  # noqa: E402
    REQUIRED_FIELDS,
    has_nonempty_value,
    is_valid_analysis,
    percentile,
)
from creative_agent.providers.qwen3vl import Qwen3VLImageAnalyzer  # noqa: E402


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases:
        raise SystemExit(f"No benchmark cases found in {path}")
    return cases


def resolve_image_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark warm Qwen3-VL image analysis")
    parser.add_argument(
        "--cases",
        default=os.environ.get(
            "VLM_BENCHMARK_CASES",
            str(PROJECT_ROOT / "data" / "benchmark" / "vlm_cases.jsonl"),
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
    analyzer._load()  # Load once so case latency measures warm inference.
    model_load_ms = (time.perf_counter() - load_started) * 1000

    rows: list[dict[str, Any]] = []
    latency_values: list[float] = []
    field_nonempty = {field: 0 for field in REQUIRED_FIELDS}
    valid_count = 0

    for case in cases:
        case_id = str(case.get("id", case.get("image", "case")))
        image_path = resolve_image_path(str(case["image"]))
        started = time.perf_counter()
        row: dict[str, Any] = {
            "id": case_id,
            "image": str(image_path),
            "ok": False,
            "valid_schema": False,
        }
        try:
            analysis = analyzer.analyze(str(image_path), request=case.get("request"))
            elapsed_ms = (time.perf_counter() - started) * 1000
            valid_schema = is_valid_analysis(analysis)
            row.update(
                {
                    "ok": True,
                    "valid_schema": valid_schema,
                    "analysis": analysis,
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            )
            if valid_schema:
                valid_count += 1
                for field in REQUIRED_FIELDS:
                    if has_nonempty_value(analysis[field]):
                        field_nonempty[field] += 1
        except Exception as exc:  # Benchmark rows retain failures for analysis.
            elapsed_ms = (time.perf_counter() - started) * 1000
            row.update(
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            )
        latency_values.append(elapsed_ms)
        rows.append(row)

    count = len(rows)
    result = {
        "cases": count,
        "model_path": model_path,
        "device": os.environ.get("QWEN3VL_DEVICE", "0"),
        "dtype": os.environ.get("QWEN3VL_DTYPE", "bfloat16"),
        "model_load_ms": round(model_load_ms, 2),
        "valid_schema_rate": valid_count / count if count else 0.0,
        "warm_latency_ms": {
            "avg": round(sum(latency_values) / count, 2) if count else 0.0,
            "p50": round(percentile(latency_values, 0.50), 2),
            "p95": round(percentile(latency_values, 0.95), 2),
        },
        "field_nonempty_rate": {
            field: field_nonempty[field] / valid_count if valid_count else 0.0
            for field in REQUIRED_FIELDS
        },
        "rows": rows,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

