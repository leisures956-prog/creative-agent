
from __future__ import annotations

import json
from pathlib import Path

from creative_agent.article_video.quality import (
    evaluate_multiscene_report,
)


def main():
    project = Path(__file__).resolve().parents[1]

    report_path = project / "results/v1.21/real_multiscene_smoke.json"
    media_path = project / (
        "results/v1.21/article_video_assembled_media_info.json"
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    media_info = json.loads(media_path.read_text(encoding="utf-8"))

    result = evaluate_multiscene_report(
        report=report,
        media_info=media_info,
        project_root=project,
    )

    output = project / "results/v1.22/v1_21_quality_eval.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved:", output)


if __name__ == "__main__":
    main()
