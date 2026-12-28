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
class SkillWorkflowTest(unittest.TestCase):
    def test_skill_context_is_returned_with_workflow(self):
        result = CreativeWorkflow().run_with_offline_assistant("根据参考图设计一张咖啡店海报")
        matches = result["skills"]["matches"]
        self.assertEqual(matches[0]["skill"], "poster_design")
        self.assertIn("poster_design", result["skills"]["injected_text"])


if __name__ == "__main__":
    unittest.main()
