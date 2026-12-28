from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.memory import MemoryRetriever, SQLiteMemoryStore, ShortTermMemory
from creative_agent.memory.retriever import extract_preferences


class MemoryTest(unittest.TestCase):
    def test_sqlite_upsert_and_search(self):
        store = SQLiteMemoryStore(":memory:")
        store.upsert("u1", "preferred_style", "cyberpunk")
        store.upsert("u1", "preferred_colors", "purple,blue")
        hits = store.search("u1", "紫色赛博朋克海报", top_k=3)
        self.assertEqual({hit.item.key for hit in hits}, {"preferred_style", "preferred_colors"})
        store.upsert("u1", "preferred_style", "minimalist")
        self.assertEqual(store.get("u1", "preferred_style").value, "minimalist")
        store.close()

    def test_short_term_is_bounded_and_summarized(self):
        memory = ShortTermMemory(max_messages=2, summary_max_chars=100)
        memory.add_turn("第一轮需求", "第一轮回复")
        memory.add_turn("第二轮需求", "第二轮回复")
        self.assertEqual([m["content"] for m in memory.messages()], ["第二轮需求", "第二轮回复"])
        self.assertIn("第一轮", memory.summary)

    def test_preference_extraction(self):
        preferences = extract_preferences("赛博朋克风格，紫色和蓝色，比例16:9")
        self.assertEqual(preferences["preferred_style"], "cyberpunk")
        self.assertEqual(preferences["preferred_colors"], "purple,blue")
        self.assertEqual(preferences["preferred_ratio"], "16:9")

    def test_composite_color_extraction(self):
        preferences = extract_preferences("我喜欢紫蓝色风格")
        self.assertEqual(preferences["preferred_colors"], "purple,blue")

    def test_retriever_builds_context(self):
        store = SQLiteMemoryStore(":memory:")
        retriever = MemoryRetriever(store)
        retriever.remember_request("u1", "我喜欢极简风格")
        context = retriever.build_context("u1", "生成产品图")
        self.assertEqual(context["long_term"][0]["memory"]["value"], "minimalist")
        self.assertIn("用户偏好", retriever.format_context(context))
        store.close()


if __name__ == "__main__":
    unittest.main()
