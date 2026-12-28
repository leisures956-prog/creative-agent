from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.adapters.offline_mock_model import OfflineCreativeChatModel
from creative_agent.adapters.qwen_agent_adapter import QwenAgentAdapter


QWEN_AGENT_AVAILABLE = importlib.util.find_spec("qwen_agent") is not None


@unittest.skipUnless(QWEN_AGENT_AVAILABLE, "qwen-agent is not installed")
class OfflineQwenAssistantTest(unittest.TestCase):
    def test_assistant_executes_two_custom_tools(self):
        assistant = QwenAgentAdapter(llm=OfflineCreativeChatModel()).build_assistant()
        responses = list(assistant.run(messages=[{
            "role": "user",
            "content": "根据参考图生成一张宣传图",
        }], lang="zh"))

        self.assertGreaterEqual(len(responses), 3)
        flattened = [message for response in responses for message in response]
        function_names = []
        for message in flattened:
            function_call = message.get("function_call")
            if function_call and function_call.get("name") not in function_names:
                function_names.append(function_call["name"])
        self.assertEqual(function_names, ["analyze_image", "generate_image"])
        self.assertIn("离线 Mock Agent", flattened[-1].get("content", ""))


if __name__ == "__main__":
    unittest.main()
