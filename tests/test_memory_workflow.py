from __future__ import annotations

import sys
from pathlib import Path
import importlib.util
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.memory import MemoryRetriever, SQLiteMemoryStore
from creative_agent.workflow.runner import CreativeWorkflow


QWEN_AGENT_AVAILABLE = importlib.util.find_spec("qwen_agent") is not None


@unittest.skipUnless(QWEN_AGENT_AVAILABLE, "qwen-agent is not installed")
class MemoryWorkflowTest(unittest.TestCase):
    def test_preferences_persist_between_requests(self):
        store = SQLiteMemoryStore(":memory:")
        retriever = MemoryRetriever(store)
        workflow = CreativeWorkflow(memory_retriever=retriever)

        workflow.run_with_offline_assistant(
            user_id="u1",
            request="我喜欢赛博朋克风格，主色是紫色和蓝色，比例16:9",
        )
        result = workflow.run_with_offline_assistant(
            user_id="u1",
            request="帮我设计一张咖啡店宣传图",
        )

        self.assertEqual(result["mode"], "offline_assistant")
        self.assertIn("preferred_style=cyberpunk", result["memory"]["injected_text"])
        self.assertIn("preferred_colors=purple,blue", result["memory"]["injected_text"])
        self.assertEqual(result["artifact"]["artifact_id"], "mock-image-1")
        store.close()


if __name__ == "__main__":
    unittest.main()
