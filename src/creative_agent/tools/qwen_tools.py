"""Qwen-Agent tool bindings for the creative workflow.

The project keeps the provider-independent tool implementations in
``mock_tools.py``.  This module only adapts their contracts to Qwen-Agent's
``BaseTool`` interface, so the workflow can be tested without making a model
request.
"""

from __future__ import annotations

from typing import Any, Iterable

from .mock_tools import (
    AnalyzeImageTool,
    GenerateImageTool,
    ImageToVideoTool,
    OptimizePromptTool,
)
from .contracts import ToolExecutionError


def build_qwen_tools(
    *,
    image_backend: AnalyzeImageTool | None = None,
    generate_backend: GenerateImageTool | None = None,
    prompt_backend: OptimizePromptTool | None = None,
    video_backend: ImageToVideoTool | None = None,
    image_ref_override: str | None = None,
    enable_recovery: bool = False,
    recovery_max_attempts: int = 3,
) -> list[Any]:
    """Build Qwen-Agent tool objects around the local tool implementations.

    Qwen-Agent is imported lazily so the deterministic workflow and its unit
    tests remain usable in environments where only the core project
    dependencies are installed.
    """

    from qwen_agent.tools import BaseTool

    image_backend = image_backend or AnalyzeImageTool()
    generate_backend = generate_backend or GenerateImageTool()
    prompt_backend = prompt_backend or OptimizePromptTool()
    video_backend = video_backend or ImageToVideoTool()

    def call_backend(holder: Any, tool_name: str, backend_call, args: dict[str, Any]) -> dict[str, Any]:
        if not enable_recovery:
            result = backend_call(**args)
            return result.data

        from creative_agent.recovery import RecoveryStateMachine

        result = RecoveryStateMachine(max_attempts=recovery_max_attempts).execute(
            tool_name,
            backend_call,
            args,
        )
        holder.last_recovery = result.to_dict()
        if not result.ok:
            raise ToolExecutionError(
                result.error_type or "recovery_failed",
                result.message or "tool recovery failed",
                retryable=False,
            )
        return result.output

    class AnalyzeImageQwenTool(BaseTool):
        name = "analyze_image"
        last_recovery: dict[str, Any] | None = None
        description = "分析参考图片的风格、配色和构图信息。"
        parameters = {
            "type": "object",
            "properties": {
                "image_ref": {
                    "type": "string",
                    "description": "参考图片路径或 URL。",
                }
            },
            "required": ["image_ref"],
        }

        def call(self, params: str | dict, **kwargs) -> dict:
            args = self._verify_json_format_args(params)

            bound_image_ref = (
                image_ref_override
                if image_ref_override is not None
                else args["image_ref"]
            )

            return call_backend(
                self,
                self.name,
                image_backend.run,
                {"image_ref": bound_image_ref},
            )

    class GenerateImageQwenTool(BaseTool):
        name = "generate_image"
        last_recovery: dict[str, Any] | None = None
        description = "根据结构化提示词生成一张宣传图。"
        parameters = {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "图片生成提示词。",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "图片宽高比，例如 16:9。",
                    "default": "16:9",
                },
            },
            "required": ["prompt"],
        }

        def call(self, params: str | dict, **kwargs) -> dict:
            args = self._verify_json_format_args(params)
            return call_backend(
                self,
                self.name,
                generate_backend.run,
                {
                    "prompt": args["prompt"],
                    "aspect_ratio": args.get("aspect_ratio", "16:9"),
                },
            )

    class OptimizePromptQwenTool(BaseTool):
        name = "optimize_prompt"
        last_recovery: dict[str, Any] | None = None
        description = "将自然语言需求改写为结构化、可执行的图片生成提示词。"
        parameters = {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "需要优化的自然语言提示词。",
                },
                "style": {
                    "type": "string",
                    "description": "期望的视觉风格。",
                    "default": "",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "图片宽高比，例如 16:9。",
                    "default": "16:9",
                },
            },
            "required": ["prompt"],
        }

        def call(self, params: str | dict, **kwargs) -> dict:
            args = self._verify_json_format_args(params)
            return call_backend(
                self,
                self.name,
                prompt_backend.run,
                {
                    "prompt": args["prompt"],
                    "style": args.get("style", ""),
                    "aspect_ratio": args.get("aspect_ratio", "16:9"),
                },
            )

    class ImageToVideoQwenTool(BaseTool):
        name = "image_to_video"
        last_recovery: dict[str, Any] | None = None
        description = "根据输入图片生成短视频。"
        parameters = {
            "type": "object",
            "properties": {
                "image_ref": {
                    "type": "string",
                    "description": "输入图片路径或 URL。",
                },
                "duration_seconds": {
                    "type": "integer",
                    "description": "视频时长，范围 1 到 10 秒。",
                    "default": 5,
                },
                "motion": {
                    "type": "string",
                    "description": "镜头或主体运动描述。",
                    "default": "slow camera push-in",
                },
                "output_format": {
                    "type": "string",
                    "description": "输出格式，例如 mp4。",
                    "default": "mp4",
                },
            },
            "required": ["image_ref"],
        }

        def call(self, params: str | dict, **kwargs) -> dict:
            args = self._verify_json_format_args(params)
            return call_backend(
                self,
                self.name,
                video_backend.run,
                {
                    "image_ref": args["image_ref"],
                    "duration_seconds": args.get("duration_seconds", 5),
                    "motion": args.get("motion", "slow camera push-in"),
                    "output_format": args.get("output_format", "mp4"),
                },
            )

    return [
        AnalyzeImageQwenTool(),
        OptimizePromptQwenTool(),
        GenerateImageQwenTool(),
        ImageToVideoQwenTool(),
    ]


def tool_names(tools: Iterable[Any]) -> list[str]:
    """Return stable names for logging and tests."""

    return [tool.name for tool in tools]
