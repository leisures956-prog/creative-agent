from __future__ import annotations

import re
from typing import Any

from .long_term import SQLiteMemoryStore
from .schemas import MemoryHit
from .short_term import ShortTermMemory


STYLE_MAP = {
    "赛博朋克": "cyberpunk",
    "极简": "minimalist",
    "复古": "vintage",
    "写实": "realistic",
    "卡通": "cartoon",
    "cyberpunk": "cyberpunk",
}
COLOR_MAP = {
    "紫色": "purple",
    "蓝色": "blue",
    "红色": "red",
    "绿色": "green",
    "黑色": "black",
    "白色": "white",
    "purple": "purple",
    "blue": "blue",
    "red": "red",
    "green": "green",
}
COMPOSITE_COLOR_MAP = {
    "紫蓝色": ("purple", "blue"),
    "紫蓝": ("purple", "blue"),
    "蓝紫色": ("blue", "purple"),
    "蓝紫": ("blue", "purple"),
    "红蓝色": ("red", "blue"),
    "红蓝": ("red", "blue"),
    "黑白色": ("black", "white"),
    "黑白": ("black", "white"),
}


def extract_preferences(text: str) -> dict[str, str]:
    """Extract a small, auditable preference subset without an LLM."""

    preferences: dict[str, str] = {}
    for source, normalized in STYLE_MAP.items():
        if source.lower() in text.lower():
            preferences["preferred_style"] = normalized
            break

    normalized_text = text.lower()
    colors: list[str] = []
    for source, values in sorted(COMPOSITE_COLOR_MAP.items(), key=lambda item: len(item[0]), reverse=True):
        if source.lower() in normalized_text:
            colors.extend(values)
    colors.extend(
        normalized
        for source, normalized in COLOR_MAP.items()
        if source.lower() in normalized_text
    )
    if colors:
        preferences["preferred_colors"] = ",".join(dict.fromkeys(colors))

    ratio = re.search(r"(\d{1,2}\s*:\s*\d{1,2})", text)
    if ratio:
        preferences["preferred_ratio"] = ratio.group(1).replace(" ", "")
    return preferences


class MemoryRetriever:
    def __init__(
        self,
        store: SQLiteMemoryStore,
        short_term: ShortTermMemory | None = None,
    ):
        self.store = store
        self.short_term = short_term or ShortTermMemory()

    def remember_request(self, user_id: str, request: str) -> dict[str, str]:
        preferences = extract_preferences(request)
        for key, value in preferences.items():
            self.store.upsert(user_id, key, value)
        self.short_term.add("user", request)
        return preferences

    def remember_response(self, response: str) -> None:
        self.short_term.add("assistant", response)

    def retrieve(self, user_id: str, query: str, top_k: int = 3) -> list[MemoryHit]:
        return self.store.search(user_id, query, top_k=top_k)

    def build_context(self, user_id: str, query: str, top_k: int = 3) -> dict[str, Any]:
        hits = self.retrieve(user_id, query, top_k=top_k)
        return {
            "short_term": self.short_term.build_context(),
            "long_term": [hit.to_dict() for hit in hits],
        }

    @staticmethod
    def format_context(context: dict[str, Any]) -> str:
        lines: list[str] = []
        summary = context.get("short_term", {}).get("summary", "")
        if summary:
            lines.append(f"近期对话摘要：{summary}")
        for hit in context.get("long_term", []):
            memory = hit["memory"]
            lines.append(f"用户偏好 {memory['key']}={memory['value']}")
        return "\n".join(lines)
