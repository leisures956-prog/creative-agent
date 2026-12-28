from __future__ import annotations

from dataclasses import asdict
from typing import Any


class ShortTermMemory:
    """Bounded conversation memory with a deterministic rolling summary."""

    def __init__(self, max_messages: int = 8, summary_max_chars: int = 500):
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2")
        self.max_messages = max_messages
        self.summary_max_chars = summary_max_chars
        self._messages: list[dict[str, str]] = []
        self._summary = ""

    def add(self, role: str, content: str) -> None:
        if role not in {"system", "user", "assistant", "function"}:
            raise ValueError(f"Unsupported message role: {role}")
        self._messages.append({"role": role, "content": str(content)})
        self._trim()

    def add_turn(self, user_content: str, assistant_content: str) -> None:
        self.add("user", user_content)
        self.add("assistant", assistant_content)

    def messages(self) -> list[dict[str, str]]:
        return [dict(message) for message in self._messages]

    @property
    def summary(self) -> str:
        return self._summary

    def build_context(self) -> dict[str, Any]:
        return {
            "summary": self._summary,
            "recent_messages": self.messages(),
        }

    def clear(self) -> None:
        self._messages.clear()
        self._summary = ""

    def _trim(self) -> None:
        overflow = len(self._messages) - self.max_messages
        if overflow <= 0:
            return
        removed = self._messages[:overflow]
        self._messages = self._messages[overflow:]
        snippets = [f"{item['role']}: {item['content']}" for item in removed]
        previous = f"{self._summary} " if self._summary else ""
        self._summary = (previous + " ".join(snippets)).strip()[-self.summary_max_chars:]
