from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


def main() -> None:
    cases_path = PROJECT_ROOT / "data" / "benchmark" / "recovery_cases.jsonl"
    cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    workflow = CreativeWorkflow(max_retries=2)
    rows = []
    initial_failures = 0
    recovered = 0
    completed = 0
    total_attempts = 0

    for case in cases:
        kwargs = {
            key: value
            for key, value in case.items()
            if key in {
                "request",
                "image_ref",
                "fail_image_first_call",
                "fail_video_first_call",
                "invalid_video_duration",
            }
        }
        result = workflow.run_with_recovery(**kwargs)
        failures = [
            event
            for event in result["trace"]
            if event["state"] == "VALIDATE" and event["status"] == "failed"
        ]
        had_failure = bool(failures)
        initial_failures += int(had_failure)
        completed += int(result["ok"])
        recovered += int(had_failure and result["ok"])
        total_attempts += sum(item["attempts"] for item in result["recovery"]["tool_results"])
        rows.append({
            "name": case["name"],
            "ok": result["ok"],
            "had_initial_failure": had_failure,
            "recovered": had_failure and result["ok"],
            "plan": result["plan"],
            "final_state": result["recovery"]["tool_results"][-1]["state"] if result["recovery"]["tool_results"] else "NONE",
        })

    result = {
        "cases": len(cases),
        "completion_rate": completed / len(cases) if cases else 0.0,
        "initial_failure_cases": initial_failures,
        "recovery_success_rate": recovered / initial_failures if initial_failures else 0.0,
        "average_tool_attempts": total_attempts / len(cases) if cases else 0.0,
        "rows": rows,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
