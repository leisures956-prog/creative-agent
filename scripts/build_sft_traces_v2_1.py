from __future__ import annotations

import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import build_sft_traces_v2 as base  # noqa: E402


def clean_creative_prompt(request: str) -> str:
    """Keep creative constraints while removing workflow-control instructions."""

    prompt = request.strip()
    for marker in ("；图片服务", "；视频服务", "，要求初始时长参数为"):
        prompt = prompt.split(marker, 1)[0]
    prompt = re.sub(r"，再生成\d+秒宣传视频。?$", "。", prompt)
    prompt = prompt.replace("后制作视频", "")
    return prompt.strip()


original_add_prompt_optimization = base.add_prompt_optimization


def add_prompt_optimization_cleaned(messages, request, style, aspect_ratio):
    return original_add_prompt_optimization(
        messages,
        clean_creative_prompt(request),
        style,
        aspect_ratio,
    )


base.add_prompt_optimization = add_prompt_optimization_cleaned
base.OUTPUT = PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v2_1.jsonl"
base.REPORT = PROJECT_ROOT / "results/v2.0/sft_trace_build_v2_1.json"


if __name__ == "__main__":
    base.main()
