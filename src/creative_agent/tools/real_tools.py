from __future__ import annotations

from typing import Any

from creative_agent.providers.qwen3vl import Qwen3VLImageAnalyzer, Qwen3VLModelError

from .contracts import ToolExecutionError, ToolResult


class Qwen3VLAnalyzeImageTool:
    """Project tool contract backed by a local Qwen3-VL analyzer."""

    name = "analyze_image"

    def __init__(self, analyzer: Qwen3VLImageAnalyzer | Any):
        self.analyzer = analyzer

    def run(self, image_ref: str) -> ToolResult:
        try:
            output = self.analyzer.analyze(image_ref)
        except Qwen3VLModelError as exc:
            raise ToolExecutionError(
                error_type="vlm_analysis_failed",
                message=str(exc),
                retryable=False,
            ) from exc
        except Exception as exc:
            raise ToolExecutionError(
                error_type="vlm_provider_error",
                message=str(exc),
                retryable=False,
            ) from exc

        return ToolResult(
            tool_name=self.name,
            ok=True,
            data={"image_ref": image_ref, **output},
        )
