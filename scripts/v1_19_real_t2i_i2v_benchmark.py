
from __future__ import annotations

import json
import time
from pathlib import Path

from creative_agent.tools.wan_t2i_tools import WanT2ITool
from creative_agent.tools.wan_tools import WanI2VTool
from creative_agent.workflow.runner import CreativeWorkflow


def resolve(project: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else project / path


def main():
    project = Path(__file__).resolve().parents[1]

    cases = [
        {
            "id": "cats_sofa",
            "request": (
                "生成一张两只虎斑猫躺在粉色沙发上的生活摄影海报，"
                "并把生成图片转换成一段镜头缓慢推近的视频"
            ),
        },
        {
            "id": "dog_beach",
            "request": (
                "生成一张人与狗在海滩上互动的生活摄影海报，"
                "并把生成图片转换成一段镜头缓慢移动的视频"
            ),
        },
        {
            "id": "classical_portrait",
            "request": (
                "生成一张古典人物肖像风格的艺术海报，"
                "并把生成图片转换成一段轻微镜头推进的视频"
            ),
        },
    ]

    workflow = CreativeWorkflow(
        max_retries=0,
        enable_prompt_optimization=False,
        enable_image_to_video=True,
        image_generator=WanT2ITool.from_env(),
        video_tool=WanI2VTool.from_env(),
    )

    rows = []

    for case in cases:
        started = time.perf_counter()

        try:
            result = workflow.run(
                request=case["request"],
                image_ref=None,
            )

            image = result.get("artifact") or {}
            video = result.get("video_artifact") or {}

            image_path = resolve(project, image.get("uri"))
            video_path = resolve(project, video.get("uri"))

            image_ok = (
                image.get("real_generation") is True
                and image_path is not None
                and image_path.is_file()
            )
            video_ok = (
                video.get("real_generation") is True
                and video_path is not None
                and video_path.is_file()
            )

            rows.append(
                {
                    "id": case["id"],
                    "ok": bool(result.get("ok")) and image_ok and video_ok,
                    "elapsed_sec": round(
                        time.perf_counter() - started,
                        2,
                    ),
                    "image": image,
                    "video": video,
                    "image_exists": image_ok,
                    "video_exists": video_ok,
                }
            )

        except Exception as exc:
            rows.append(
                {
                    "id": case["id"],
                    "ok": False,
                    "elapsed_sec": round(
                        time.perf_counter() - started,
                        2,
                    ),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    total = len(rows)
    completed = sum(row["ok"] for row in rows)
    real_images = sum(
        row.get("image", {}).get("real_generation") is True
        for row in rows
    )
    real_videos = sum(
        row.get("video", {}).get("real_generation") is True
        for row in rows
    )

    summary = {
        "version": "v1.19",
        "cases": total,
        "completed": completed,
        "completion_rate": completed / total if total else 0.0,
        "real_image_count": real_images,
        "real_video_count": real_videos,
        "rows": rows,
        "note": (
            "Real Wan2.1 T2I followed by real Wan2.1 I2V. "
            "Manual visual quality review is still required."
        ),
    }

    output = project / "results/v1.19/real_t2i_i2v_benchmark.json"
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", output)


if __name__ == "__main__":
    main()
