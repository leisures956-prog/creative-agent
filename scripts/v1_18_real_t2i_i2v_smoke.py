
from __future__ import annotations

import json
import os

from creative_agent.tools.wan_t2i_tools import WanT2ITool
from creative_agent.tools.wan_tools import WanI2VTool
from creative_agent.workflow.runner import CreativeWorkflow


def main():
    request = os.getenv(
        "CREATIVE_REQUEST",
        "生成一张两只虎斑猫躺在粉色沙发上的生活海报，"
        "并把生成的图片转换成一段镜头缓慢推近的视频",
    )

    workflow = CreativeWorkflow(
        max_retries=0,
        enable_prompt_optimization=False,
        enable_image_to_video=True,
        image_generator=WanT2ITool.from_env(),
        video_tool=WanI2VTool.from_env(),
    )

    result = workflow.run(request=request, image_ref=None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
