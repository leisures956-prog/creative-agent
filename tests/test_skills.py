from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.skills import SkillRegistry, SkillRouter


PY_YAML_AVAILABLE = importlib.util.find_spec("yaml") is not None


@unittest.skipUnless(PY_YAML_AVAILABLE, "PyYAML is not installed")
class SkillRouterTest(unittest.TestCase):
    def test_registry_loads_definitions(self):
        registry = SkillRegistry.default()
        self.assertEqual(registry.names(), [
            "image_generation",
            "poster_design",
            "prompt_optimization",
            "video_generation",
        ])

    def test_route_poster_and_video(self):
        router = SkillRouter()
        poster = router.route("设计一张赛博朋克咖啡店海报", top_k=3)
        video = router.route("把图片做成5秒图生视频", top_k=3)
        self.assertEqual(poster[0].skill.name, "poster_design")
        self.assertEqual(video[0].skill.name, "video_generation")

    def test_priority_keywords_resolve_prompt_and_image_collision(self):
        router = SkillRouter()
        prompt = router.route("帮我优化这段图片生成提示词", top_k=3)
        image = router.route("根据参考图生成一张宣传图", top_k=3)
        self.assertEqual(prompt[0].skill.name, "prompt_optimization")
        self.assertEqual(image[0].skill.name, "image_generation")

    def test_injection_contains_tools(self):
        router = SkillRouter()
        text = router.format_matches(router.route("优化图片生成提示词", top_k=2))
        self.assertIn("prompt_optimization", text)
        self.assertIn("optimize_prompt", text)


if __name__ == "__main__":
    unittest.main()
