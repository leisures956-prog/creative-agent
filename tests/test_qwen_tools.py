from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.tools.mock_tools import GenerateImageTool
from creative_agent.tools.qwen_tools import build_qwen_tools, tool_names


QWEN_AGENT_AVAILABLE = importlib.util.find_spec("qwen_agent") is not None


@unittest.skipUnless(QWEN_AGENT_AVAILABLE, "qwen-agent is not installed")
class QwenToolBindingTest(unittest.TestCase):
    def test_tool_names_and_calls(self):
        tools = build_qwen_tools()
        self.assertEqual(
            tool_names(tools),
            ["analyze_image", "optimize_prompt", "generate_image", "image_to_video"],
        )

        analysis = tools[0].call({"image_ref": "ref.png"})
        self.assertEqual(analysis["style"], "cyberpunk")

        optimized = tools[1].call({"prompt": "咖啡店海报", "style": "cyberpunk"})
        self.assertIn("optimized_prompt", optimized)

        artifact = tools[2].call({"prompt": "海报", "aspect_ratio": "1:1"})
        self.assertEqual(artifact["aspect_ratio"], "1:1")

        video = tools[3].call({"image_ref": "poster.png", "duration_seconds": 5})
        self.assertEqual(video["duration_seconds"], 5)

    def test_required_parameter_is_validated(self):
        tools = build_qwen_tools()
        with self.assertRaises(Exception):
            tools[0].call({})

    def test_recovery_wrapper_retries_backend_timeout(self):
        tools = build_qwen_tools(
            generate_backend=GenerateImageTool(fail_first_call=True),
            enable_recovery=True,
            recovery_max_attempts=2,
        )
        artifact = tools[2].call({"prompt": "海报"})
        self.assertEqual(artifact["artifact_id"], "mock-image-2")
        self.assertEqual(tools[2].last_recovery["attempts"], 2)
        self.assertEqual(tools[2].last_recovery["state"], "SUCCEEDED")


if __name__ == "__main__":
    unittest.main()


def test_image_ref_override_uses_runtime_path():
    from creative_agent.tools.qwen_tools import build_qwen_tools

    tools = build_qwen_tools(
        image_ref_override="real/input/cat.jpg"
    )

    result = tools[0].call({
        "image_ref": "reference_0001.png"
    })

    assert result["image_ref"] == "real/input/cat.jpg"
