from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.tools.mock_tools import ImageToVideoTool, OptimizePromptTool


class MultiSkillMockToolTest(unittest.TestCase):
    def test_optimize_prompt_returns_structured_fields(self):
        result = OptimizePromptTool().run("咖啡店宣传图", style="cyberpunk")
        self.assertTrue(result.ok)
        self.assertIn("optimized_prompt", result.data)
        self.assertEqual(result.data["style"], "cyberpunk")

    def test_image_to_video_returns_video_artifact(self):
        result = ImageToVideoTool().run("poster.png", duration_seconds=5)
        self.assertTrue(result.ok)
        self.assertEqual(result.data["artifact_id"], "mock-video-1")
        self.assertEqual(result.data["output_format"], "mp4")


if __name__ == "__main__":
    unittest.main()
