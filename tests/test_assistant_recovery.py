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
class AssistantRecoveryTest(unittest.TestCase):
    def test_assistant_recovers_tool_timeout_inside_function_call(self):
        result = CreativeWorkflow(max_retries=2).run_with_offline_assistant(
            request="根据参考图生成一张宣传图",
            image_ref="reference.png",
            fail_image_first_call=True,
            enable_recovery=True,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["plan"], ["analyze_image", "generate_image"])
        self.assertEqual(result["artifact"]["artifact_id"], "mock-image-2")
        recovery = result["recovery"]["tools"]["generate_image"]
        self.assertEqual(recovery["attempts"], 2)
        self.assertEqual(recovery["state"], "SUCCEEDED")


if __name__ == "__main__":
    unittest.main()
