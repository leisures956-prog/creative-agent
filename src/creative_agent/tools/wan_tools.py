from __future__ import annotations

import os
from pathlib import Path

from creative_agent.providers.wan2_1 import WanI2VProvider
from .contracts import ToolExecutionError, ToolResult


class WanI2VTool:
    name = "image_to_video"

    def __init__(self, provider: WanI2VProvider):
        self.provider = provider

    @classmethod
    def from_env(cls) -> "WanI2VTool":
        project = Path(__file__).resolve().parents[3]

        provider = WanI2VProvider(
            repo_dir=os.environ.get(
                "WAN_REPO_DIR",
                str(project / "upstream/generation/Wan2.1"),
            ),
            model_dir=os.environ.get(
                "WAN_MODEL_DIR",
                str(project / "models/generation/Wan2.1-I2V-14B-480P"),
            ),
            output_dir=os.environ.get(
                "WAN_OUTPUT_DIR",
                str(project / "results/v1.16"),
            ),
            device=os.environ.get("WAN_DEVICE", "0"),
            python_executable=os.environ.get("WAN_PYTHON") or None,
        )
        return cls(provider)

    def run(
        self,
        image_ref: str,
        duration_seconds: int = 5,
        motion: str = "slow camera push-in",
        output_format: str = "mp4",
        prompt: str = "",
    ) -> ToolResult:
        if output_format != "mp4":
            raise ToolExecutionError(
                "invalid_parameter",
                "Wan2.1 provider currently supports mp4 only",
                retryable=False,
            )

        if not prompt.strip():
            prompt = f"保持参考图主体一致，{motion}"

        frame_num = max(
            5,
            4 * round(duration_seconds * 16 / 4) + 1,
        )

        try:
            artifact = self.provider.generate_video(
                image_ref=image_ref,
                prompt=prompt,
                frame_num=frame_num,
                sample_steps=20,
                seed=42,
            )
        except Exception as exc:
            raise ToolExecutionError(
                "provider_error",
                str(exc),
                retryable=False,
            ) from exc

        return ToolResult(
            tool_name=self.name,
            ok=True,
            data=artifact,
        )
