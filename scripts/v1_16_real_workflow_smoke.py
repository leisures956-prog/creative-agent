from __future__ import annotations

import gc
import json
import os

import torch

from creative_agent.providers.qwen3vl import Qwen3VLImageAnalyzer
from creative_agent.tools.contracts import ToolResult
from creative_agent.tools.wan_tools import WanI2VTool
from creative_agent.workflow.runner import CreativeWorkflow


class FixedAnalysisTool:
    name = "analyze_image"

    def __init__(self, analysis: dict):
        self.analysis = analysis

    def run(self, image_ref: str) -> ToolResult:
        output = dict(self.analysis)
        output["image_ref"] = image_ref
        return ToolResult(
            tool_name=self.name,
            ok=True,
            data=output,
        )


def main() -> None:
    model_path = os.environ["QWEN3VL_MODEL_PATH"]
    image_path = os.environ["IMAGE_PATH"]

    analyzer = Qwen3VLImageAnalyzer(model_path=model_path)
    image_analysis = analyzer.analyze(image_path)

    # 释放 Qwen3-VL，避免与 Wan2.1 同时占用显存
    del analyzer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    workflow = CreativeWorkflow(
        max_retries=0,
        enable_prompt_optimization=False,
        enable_image_to_video=True,
        image_tool=FixedAnalysisTool(image_analysis),
        video_tool=WanI2VTool.from_env(),
    )

    result = workflow.run(
        request=os.environ.get(
            "CREATIVE_REQUEST",
            "根据参考图生成一段与图片内容一致的宠物生活视频",
        ),
        image_ref=image_path,
    )

    result["mode"] = "sequential_real_vlm_analysis+wan2_1"
    result["real_vlm_analysis"] = image_analysis

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
