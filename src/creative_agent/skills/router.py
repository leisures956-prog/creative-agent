from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .registry import SkillDefinition, SkillRegistry


@dataclass(frozen=True)
class SkillMatch:
    skill: SkillDefinition
    score: float
    matched_keywords: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill.name,
            "score": self.score,
            "matched_keywords": list(self.matched_keywords),
            "required_tools": list(self.skill.required_tools),
        }


class SkillRouter:
    """Deterministic keyword router used before adding semantic retrieval."""

    def __init__(self, registry: SkillRegistry | None = None, min_score: float = 0.0):
        self.registry = registry or SkillRegistry.default()
        self.min_score = min_score

    def route(self, query: str, top_k: int = 3) -> list[SkillMatch]:
        normalized = query.lower()
        matches: list[SkillMatch] = []
        for skill in self.registry.all():
            matched: list[str] = []
            score = 0.0
            for keyword in skill.keywords:
                candidate = keyword.lower()
                if candidate and candidate in normalized:
                    matched.append(keyword)
                    score += 1.0 + min(len(candidate), 8) / 8.0
            for keyword in skill.priority_keywords:
                candidate = keyword.lower()
                if candidate and candidate in normalized:
                    if keyword not in matched:
                        matched.append(keyword)
                    score += skill.priority_weight + min(len(candidate), 8) / 8.0
            if skill.name.lower() in normalized:
                score += 1.0
            if score > self.min_score:
                matches.append(SkillMatch(skill=skill, score=score, matched_keywords=tuple(matched)))

        matches.sort(key=lambda item: (-item.score, item.skill.name))
        return matches[:top_k]

    @staticmethod
    def format_matches(matches: list[SkillMatch]) -> str:
        if not matches:
            return ""
        lines = ["相关创作技能："]
        for match in matches:
            skill = match.skill
            lines.append(f"- {skill.name}: {skill.description}")
            if skill.required_tools:
                lines.append(f"  可用工具: {', '.join(skill.required_tools)}")
            if skill.system_prompt:
                lines.append(f"  执行要求: {skill.system_prompt}")
        return "\n".join(lines)
