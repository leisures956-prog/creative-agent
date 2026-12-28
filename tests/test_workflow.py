from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.workflow.runner import CreativeWorkflow, build_generation_prompt
from creative_agent.tools.contracts import ToolResult


class CreativeWorkflowTest(unittest.TestCase):
    def test_generation_prompt_uses_vlm_subject_and_composition(self):
        prompt = build_generation_prompt(
            "根据参考图生成一张宠物宣传图",
            {
                "subject": "两只虎斑猫在沙发上睡觉",
                "style": "自然主义摄影",
                "colors": ["粉色", "棕色"],
                "composition": "俯拍构图",
                "text": [""],
            },
        )
        self.assertIn("两只虎斑猫", prompt)
        self.assertIn("自然主义摄影", prompt)
        self.assertIn("俯拍构图", prompt)
        self.assertNotIn("Neon Café", prompt)

    def test_retries_transient_failure(self):
        result = CreativeWorkflow(max_retries=2).run(
            request="根据参考图设计海报",
            image_ref="ref.png",
            fail_image_first_call=True,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["artifact"]["artifact_id"], "mock-image-2")
        statuses = [event["status"] for event in result["trace"]]
        self.assertIn("retrying", statuses)
        self.assertIn("success", statuses)

    def test_plan_contains_image_analysis(self):
        result = CreativeWorkflow().run("分析这张参考图片并生成海报", image_ref="reference-cafe.png")
        self.assertEqual(result["plan"], ["analyze_image", "generate_image"])
        self.assertEqual(result["mode"], "deterministic_baseline")

    def test_real_path_inserts_prompt_optimization_before_generation(self):
        class FakeImageTool:
            def run(self, image_ref):
                return ToolResult(
                    tool_name="analyze_image",
                    ok=True,
                    data={
                        "image_ref": image_ref,
                        "subject": "两只猫",
                        "style": "自然主义摄影",
                        "colors": ["粉色"],
                        "composition": "俯拍",
                        "text": [],
                    },
                )

        result = CreativeWorkflow(
            image_tool=FakeImageTool(),
            enable_prompt_optimization=True,
        ).run(
            "根据参考图生成宠物海报",
            image_ref="cats.jpg",
        )

        self.assertEqual(
            result["plan"],
            ["analyze_image", "optimize_prompt", "generate_image"],
        )
        self.assertEqual(
            [event["tool_name"] for event in result["trace"]],
            ["analyze_image", "optimize_prompt", "generate_image"],
        )
        self.assertIn("两只猫", result["artifact"]["prompt"])
        self.assertTrue(result["prompt_optimization"])

    def test_real_path_can_chain_image_to_video(self):
        class FakeImageTool:
            def run(self, image_ref):
                return ToolResult(
                    tool_name="analyze_image",
                    ok=True,
                    data={
                        "image_ref": image_ref,
                        "subject": "两只猫",
                        "style": "自然主义摄影",
                        "colors": ["粉色"],
                        "composition": "俯拍",
                        "text": [],
                    },
                )

        result = CreativeWorkflow(
            image_tool=FakeImageTool(),
            enable_prompt_optimization=True,
            enable_image_to_video=True,
        ).run(
            "根据参考图生成宠物海报并制作短视频",
            image_ref="cats.jpg",
        )

        self.assertEqual(
            result["plan"],
            ["analyze_image", "optimize_prompt", "generate_image", "image_to_video"],
        )
        self.assertEqual(
            [event["tool_name"] for event in result["trace"]],
            ["analyze_image", "optimize_prompt", "generate_image", "image_to_video"],
        )
        self.assertEqual(result["video_artifact"]["output_format"], "mp4")


if __name__ == "__main__":
    unittest.main()
