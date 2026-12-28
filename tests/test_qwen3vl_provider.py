from __future__ import annotations

from creative_agent.providers.qwen3vl import (
    Qwen3VLImageAnalyzer,
    extract_json_object,
    normalize_analysis,
)
from creative_agent.tools.real_tools import Qwen3VLAnalyzeImageTool


def test_extract_json_from_markdown_fence() -> None:
    result = extract_json_object('结果如下：```json\n{"style":"cyberpunk"}\n```')
    assert result == {"style": "cyberpunk"}


def test_normalize_analysis_keeps_stable_fields() -> None:
    result = normalize_analysis(
        {
            "subject": "poster",
            "style": "cyberpunk",
            "colors": "purple",
            "composition": "center",
            "text": None,
        }
    )
    assert result == {
        "subject": "poster",
        "style": "cyberpunk",
        "colors": ["purple"],
        "composition": "center",
        "text": [],
    }


def test_real_tool_uses_injected_analyzer() -> None:
    class FakeAnalyzer:
        def analyze(self, image_path: str) -> dict:
            assert image_path == "demo.jpg"
            return {
                "subject": "poster",
                "style": "cyberpunk",
                "colors": ["purple", "blue"],
                "composition": "center",
                "text": ["Neon Café"],
            }

    result = Qwen3VLAnalyzeImageTool(FakeAnalyzer()).run("demo.jpg")
    assert result.ok is True
    assert result.data["style"] == "cyberpunk"


def test_qwen3vl_runtime_defaults_are_single_gpu(monkeypatch) -> None:
    monkeypatch.delenv("QWEN3VL_DEVICE", raising=False)
    monkeypatch.delenv("QWEN3VL_DTYPE", raising=False)
    monkeypatch.delenv("QWEN3VL_ATTN_IMPLEMENTATION", raising=False)

    analyzer = Qwen3VLImageAnalyzer(model_path="demo-model")

    assert analyzer.device == 0
    assert analyzer.dtype_name == "bfloat16"
    assert analyzer.attn_implementation == "eager"
