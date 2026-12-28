
from __future__ import annotations

import os
from pathlib import Path

from creative_agent.providers.generation import GenerationRequest
from creative_agent.providers.wan2_1_t2i import WanT2IProvider

from .contracts import ToolExecutionError, ToolResult


class WanT2ITool:
    name = "generate_image"

    def __init__(self, provider: WanT2IProvider):
        self.provider = provider

    @classmethod
    def from_env(cls) -> "WanT2ITool":
        project = Path(__file__).resolve().parents[3]

        repo_dir = os.getenv(
            "WAN_REPO_DIR",
            str(project / "upstream/generation/Wan2.1"),
        )
        model_dir = os.getenv(
            "WAN_T2I_MODEL_DIR",
            str(project / "models/generation/Wan2.1-T2V-14B"),
        )
        output_dir = os.getenv(
            "WAN_T2I_OUTPUT_DIR",
            str(project / "results/v1.18/generated_images"),
        )

        provider = WanT2IProvider(
            repo_dir=repo_dir,
            model_dir=model_dir,
            output_dir=output_dir,
            device=os.getenv(
                "WAN_T2I_DEVICE",
                os.getenv("WAN_DEVICE", "0"),
            ),
            python_executable=os.getenv(
                "WAN_T2I_PYTHON",
                os.getenv("WAN_PYTHON"),
            ),
            size=os.getenv("WAN_T2I_SIZE", "1024*1024"),
            offload_model=True,
        )
        return cls(provider)

    def run(
        self,
        prompt: str,
        aspect_ratio: str = "16:9",
    ) -> ToolResult:
        try:
            request = GenerationRequest(
                prompt=prompt,
                output_type="image",
                aspect_ratio=aspect_ratio,
                metadata={
                    "seed": int(os.getenv("WAN_T2I_SEED", "42")),
                    "sample_steps": int(
                        os.getenv("WAN_T2I_SAMPLE_STEPS", "50")
                    ),
                },
            )
            artifact = self.provider.generate(request)
            return ToolResult(
                tool_name=self.name,
                ok=True,
                data=artifact.model_dump(),
            )
        except Exception as exc:
            raise ToolExecutionError(
                error_type="provider_error",
                message=str(exc),
                retryable=False,
            ) from exc
