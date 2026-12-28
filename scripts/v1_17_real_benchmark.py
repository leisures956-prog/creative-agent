from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def extract_result(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    matches = []

    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue

        if isinstance(value, dict) and "video_artifact" in value:
            matches.append(value)

    return matches[-1] if matches else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/benchmark/article_video/v1_17/real_video_cases.jsonl",
    )
    parser.add_argument(
        "--output",
        default="results/v1.17/real_video_benchmark.json",
    )
    parser.add_argument("--max-cases", type=int, default=3)
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]
    smoke = project / "scripts/v1_16_real_workflow_smoke.py"
    output_path = project / args.output
    output_dir = project / "results/v1.17/videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cases = [
        json.loads(line)
        for line in (project / args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_cases]

    rows = []

    for index, case in enumerate(cases, start=1):
        case_id = case["id"]
        image_path = project / case["image"]
        log_path = project / "results/v1.17" / f"{case_id}.wan.log"

        print(
            f"[{index}/{len(cases)}] running {case_id}",
            flush=True,
        )

        env = os.environ.copy()
        env["IMAGE_PATH"] = str(image_path)
        env["CREATIVE_REQUEST"] = case["request"]
        env["WAN_OUTPUT_DIR"] = str(output_dir)
        env["WAN_LOG_PATH"] = str(log_path)

        started = time.perf_counter()
        completed = subprocess.run(
            [sys.executable, str(smoke)],
            cwd=str(project),
            env=env,
            capture_output=True,
            text=True,
        )
        elapsed_sec = time.perf_counter() - started

        result = extract_result(completed.stdout)

        if result is None:
            row = {
                "id": case_id,
                "ok": False,
                "real_generation": False,
                "elapsed_sec": round(elapsed_sec, 3),
                "returncode": completed.returncode,
                "error": "workflow_json_not_found",
                "stderr_tail": completed.stderr[-2000:],
                "stdout_tail": completed.stdout[-2000:],
            }
        else:
            video = result.get("video_artifact") or {}
            row = {
                "id": case_id,
                "ok": bool(result.get("ok")),
                "real_generation": bool(video.get("real_generation")),
                "provider": video.get("provider"),
                "video_uri": video.get("uri"),
                "width": video.get("width"),
                "height": video.get("height"),
                "duration_sec": video.get("duration_sec"),
                "elapsed_sec": round(elapsed_sec, 3),
                "image_analysis": result.get("image_analysis"),
            }

        rows.append(row)
        print(
            f"[{index}/{len(cases)}] finished {case_id}: ok={row['ok']}",
            flush=True,
        )

    completed_count = sum(row["ok"] for row in rows)
    real_count = sum(row["real_generation"] for row in rows)
    elapsed_values = [row["elapsed_sec"] for row in rows]

    report = {
        "version": "v1.17",
        "cases": len(rows),
        "completed": completed_count,
        "completion_rate": completed_count / len(rows) if rows else 0.0,
        "real_generation_cases": real_count,
        "real_generation_rate": real_count / len(rows) if rows else 0.0,
        "average_elapsed_sec": (
            sum(elapsed_values) / len(elapsed_values)
            if elapsed_values
            else 0.0
        ),
        "rows": rows,
        "note": (
            "Real Qwen3-VL analysis followed by real Wan2.1 I2V. "
            "This is a small smoke benchmark, not a human quality evaluation."
        ),
    }

    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
