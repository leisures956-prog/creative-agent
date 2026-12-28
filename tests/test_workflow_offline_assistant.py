from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


QWEN_AGENT_AVAILABLE = importlib.util.find_spec("qwen_agent") is not None


@unittest.skipUnless(QWEN_AGENT_AVAILABLE, "qwen-agent is not installed")
class OfflineAssistantWorkflowTest(unittest.TestCase):
    def test_offline_assistant_is_connected_to_workflow(self):
        result = CreativeWorkflow().run_with_offline_assistant(
            request="根据参考图生成宣传图",
            image_ref="ref.png",
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["mode"], "offline_assistant")
        self.assertEqual(result["plan"], ["analyze_image", "generate_image"])
        self.assertEqual(result["artifact"]["artifact_id"], "mock-image-1")
        self.assertEqual([event["status"] for event in result["trace"]], ["success", "success"])
        self.assertGreaterEqual(result["assistant_snapshot_count"], 3)


if __name__ == "__main__":
    unittest.main()
