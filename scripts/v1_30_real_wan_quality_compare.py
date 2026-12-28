from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from creative_agent.tools.wan_tools import WanI2VTool


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[1]

    source = Path(
        os.environ.get(
            "V130_SOURCE_IMAGE",
            str(project / "data/dev/images/coco.jpg"),
        )
    )
    if not source.is_absolute():
        source = project / source

    if not source.is_file():
        raise FileNotFoundError(f"source image not found: {source}")

    output_dir = project / "results/v1.30/videos"
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["WAN_OUTPUT_DIR"] = str(output_dir)

    tool = WanI2VTool.from_env()

    cases = [
        (
            "original",
            "主人伸手抚摸两只虎斑猫，"
            "镜头缓慢推近，保持猫咪与粉色沙发主体一致，"
            "画面自然，不添加文字或字幕。",
        ),
        (
            "fallback_hand_free",
            "两只虎斑猫在粉色沙发上自然呼吸并轻微转头，"
            "镜头缓慢推近，主人不进入画面，"
            "手和手臂不出现，保持猫咪与粉色沙发一致，"
            "不添加文字或字幕。",
        ),
    ]

    rows = []

    for label, prompt in cases:
        try:
            result = tool.run(
                image_ref=str(source),
                duration_seconds=5,
                motion="slow camera push-in",
                output_format="mp4",
                prompt=prompt,
            )
        except TypeError:
            result = tool.run(
                image_ref=str(source),
                duration_seconds=5,
                motion="slow camera push-in",
                output_format="mp4",
            )

        artifact = dict(result.data)
        uri = str(artifact["uri"])

        if uri.startswith("mock://"):
            raise RuntimeError(f"{label} returned mock artifact: {uri}")

        generated = Path(uri)
        if not generated.is_absolute():
            generated = project / generated

        if not generated.is_file():
            raise FileNotFoundError(generated)

        canonical = output_dir / f"{label}.mp4"
        if generated.resolve() != canonical.resolve():
            shutil.copy2(generated, canonical)

        rows.append(
            {
                "label": label,
                "prompt": prompt,
                "artifact": artifact,
                "generated_path": str(generated),
                "canonical_path": str(canonical),
                "real_generation": artifact.get("real_generation"),
                "exists": canonical.is_file(),
                "size_bytes": canonical.stat().st_size,
                "sha256": sha256(canonical),
            }
        )

    report = {
        "version": "v1.30",
        "source_image": str(source),
        "cases": rows,
        "manual_review_required": True,
        "automatic_quality_gate": "not_run",
        "gpu_used": True,
        "note": (
            "Real Wan I2V original/fallback comparison. "
            "Visual quality must be judged manually; "
            "this report does not claim automatic deformation detection."
        ),
    }

    output = project / "results/v1.30/v1_30_real_wan_quality_compare.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("saved:", output)


if __name__ == "__main__":
    main()
