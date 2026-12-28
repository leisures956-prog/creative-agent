from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    description: str
    keywords: tuple[str, ...] = field(default_factory=tuple)
    priority_keywords: tuple[str, ...] = field(default_factory=tuple)
    priority_weight: float = 3.0
    required_tools: tuple[str, ...] = field(default_factory=tuple)
    system_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SkillRegistry:
    def __init__(self, definitions_dir: str | Path):
        self.definitions_dir = Path(definitions_dir)
        self._skills: dict[str, SkillDefinition] = {}
        self.load()

    @classmethod
    def default(cls) -> "SkillRegistry":
        return cls(Path(__file__).resolve().parent / "definitions")

    def load(self) -> None:
        self._skills.clear()
        if not self.definitions_dir.exists():
            raise FileNotFoundError(f"Skill definitions directory not found: {self.definitions_dir}")
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to load skill definitions") from exc

        for path in sorted(self.definitions_dir.glob("*.yaml")):
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            skill = SkillDefinition(
                name=str(payload["name"]),
                description=str(payload.get("description", "")),
                keywords=tuple(str(item) for item in payload.get("keywords", [])),
                priority_keywords=tuple(str(item) for item in payload.get("priority_keywords", [])),
                priority_weight=float(payload.get("priority_weight", 3.0)),
                required_tools=tuple(str(item) for item in payload.get("required_tools", [])),
                system_prompt=str(payload.get("system_prompt", "")),
            )
            if skill.name in self._skills:
                raise ValueError(f"Duplicate skill name: {skill.name}")
            self._skills[skill.name] = skill

    def get(self, name: str) -> SkillDefinition:
        return self._skills[name]

    def all(self) -> list[SkillDefinition]:
        return list(self._skills.values())

    def names(self) -> list[str]:
        return sorted(self._skills)
