from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from creative_agent.providers.wan2_1 import WanI2VProvider


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]

    repo_dir = Path(
        os.environ.get(
            "WAN_REPO_DIR",
            project / "upstream/generation/Wan2.1",
        )
    )
    model_dir = Path(
        os.environ.get(
            "WAN_MODEL_DIR",
            project / "models/generation/Wan2.1-I2V-14B-480P",
        )
    )
    image_path = Path(
        os.environ.get(
            "WAN_IMAGE",
            project / "data/dev/images/coco.jpg",
        )
    )
    output_path = Path(
        os.environ.get(
            "WAN_OUTPUT",
            project / "results/v1.16/wan_i2v_real.mp4",
        )
    )

    provider = WanI2VProvider(
        repo_dir=repo_dir,
        model_dir=model_dir,
        output_dir=output_path.parent,
        device=os.environ.get("WAN_DEVICE", "0"),
        frame_num=41,
    )

    prompt = os.environ.get(
        "WAN_PROMPT",
        "两只虎斑猫在粉色沙发上轻微呼吸，"
        "镜头缓慢推近，保持猫咪、沙发和遥控器一致，"
        "生活摄影风格，无新增人物，无文字。",
    )

    if not args.real:
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "provider_config_only",
                    "repo_dir": str(repo_dir),
                    "model_dir": str(model_dir),
                    "image": str(image_path),
                    "output": str(output_path),
                    "real_generation": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    artifact = provider.generate_video(
        image_ref=str(image_path),
        prompt=prompt,
        output_path=output_path,
        frame_num=41,
        sample_steps=20,
        seed=42,
    )

    print(
        json.dumps(
            {
                "ok": True,
                "mode": "wan2_1_local_real",
                "artifact": artifact,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
