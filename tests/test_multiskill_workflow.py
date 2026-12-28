from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


QWEN_AGENT_AVAILABLE = importlib.util.find_spec("qwen_agent") is not None
PY_YAML_AVAILABLE = importlib.util.find_spec("yaml") is not None


@unittest.skipUnless(QWEN_AGENT_AVAILABLE and PY_YAML_AVAILABLE, "Qwen-Agent or PyYAML is not installed")
class MultiSkillWorkflowTest(unittest.TestCase):
    def test_prompt_optimization_tool_is_executed(self):
        result = CreativeWorkflow().run_with_offline_assistant("帮我优化这段图片生成提示词")
        self.assertTrue(result["ok"])
        self.assertEqual(result["plan"], ["optimize_prompt"])
        self.assertIn("optimized_prompt", result["artifact"])
        matched_skills = [item["skill"] for item in result["skills"]["matches"]]
        self.assertEqual(matched_skills[0], "prompt_optimization")
        self.assertIn("prompt_optimization", matched_skills)

    def test_image_to_video_tool_is_executed(self):
        result = CreativeWorkflow().run_with_offline_assistant(
            "把这张海报做成5秒图生视频",
            image_ref="poster.png",
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["plan"], ["image_to_video"])
        self.assertEqual(result["artifact"]["duration_seconds"], 5)
        self.assertEqual(result["skills"]["matches"][0]["skill"], "video_generation")


if __name__ == "__main__":
    unittest.main()
