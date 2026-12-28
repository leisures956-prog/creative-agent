from __future__ import annotations

from typing import Any

from .contracts import ToolExecutionError, ToolResult


class AnalyzeImageTool:
    name = "analyze_image"

    def run(self, image_ref: str) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            ok=True,
            data={
                "image_ref": image_ref,
                "style": "cyberpunk",
                "colors": ["purple", "blue"],
                "composition": "centered product shot",
            },
        )


class GenerateImageTool:
    name = "generate_image"

    def __init__(self, fail_first_call: bool = False):
        self.fail_first_call = fail_first_call
        self.calls = 0

    def run(self, prompt: str, aspect_ratio: str = "16:9") -> ToolResult:
        self.calls += 1
        if self.fail_first_call and self.calls == 1:
            raise ToolExecutionError(
                error_type="provider_timeout",
                message="mock image provider timed out",
                retryable=True,
            )
        return ToolResult(
            tool_name=self.name,
            ok=True,
            data={
                "artifact_id": f"mock-image-{self.calls}",
                "prompt": prompt,
                "aspect_ratio": aspect_ratio,
            },
        )


class OptimizePromptTool:
    """Deterministic prompt-optimization backend used by the offline path."""

    name = "optimize_prompt"

    def run(self, prompt: str, style: str = "", aspect_ratio: str = "16:9") -> ToolResult:
        if not prompt or not prompt.strip():
            raise ToolExecutionError(
                error_type="invalid_parameter",
                message="prompt must not be empty",
                retryable=False,
            )

        style_text = style.strip() or "modern commercial"
        optimized = (
            f"主体：{prompt.strip()}；风格：{style_text}；"
            f"构图：主体清晰、视觉中心明确；比例：{aspect_ratio}；"
            "光线：柔和且有层次；输出适合图像生成模型。"
        )
        return ToolResult(
            tool_name=self.name,
            ok=True,
            data={
                "original_prompt": prompt,
                "optimized_prompt": optimized,
                "style": style_text,
                "aspect_ratio": aspect_ratio,
                "negative_prompt": "低清晰度、文字乱码、主体变形、重复元素",
            },
        )


class ImageToVideoTool:
    """Deterministic image-to-video backend for workflow and failure tests."""

    name = "image_to_video"

    def __init__(self, fail_first_call: bool = False):
        self.fail_first_call = fail_first_call
        self.calls = 0

    def run(
        self,
        image_ref: str,
        duration_seconds: int = 5,
        motion: str = "slow camera push-in",
        output_format: str = "mp4",
    ) -> ToolResult:
        self.calls += 1
        if not image_ref or not image_ref.strip():
            raise ToolExecutionError(
                error_type="invalid_parameter",
                message="image_ref must not be empty",
                retryable=False,
            )
        if duration_seconds < 1 or duration_seconds > 10:
            raise ToolExecutionError(
                error_type="invalid_parameter",
                message="duration_seconds must be between 1 and 10",
                retryable=False,
            )
        if self.fail_first_call and self.calls == 1:
            raise ToolExecutionError(
                error_type="provider_timeout",
                message="mock video provider timed out",
                retryable=True,
            )
        return ToolResult(
            tool_name=self.name,
            ok=True,
            data={
                "artifact_id": f"mock-video-{self.calls}",
                "image_ref": image_ref,
                "duration_seconds": duration_seconds,
                "motion": motion,
                "output_format": output_format,
            },
        )
