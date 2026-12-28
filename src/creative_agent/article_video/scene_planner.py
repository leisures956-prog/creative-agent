from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class Scene:
    index: int
    text: str
    duration_sec: int
    prompt: str


@dataclass(frozen=True)
class ArticleVideoPlan:
    article_text: str
    duration_sec: int
    language: str
    required_entities: list[str]
    scenes: list[Scene]

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(article_text: str) -> list[str]:
    text = " ".join(article_text.split()).strip()
    if not text:
        return []

    parts = re.split(r"(?<=[。！？!?])\s*", text)
    return [part.strip() for part in parts if part.strip()]


def build_article_video_plan(
    article_text: str,
    duration_sec: int,
    required_entities: Iterable[str] = (),
    language: str = "zh-CN",
) -> ArticleVideoPlan:
    sentences = split_sentences(article_text)

    if not sentences:
        raise ValueError("article_text must contain at least one sentence")

    if duration_sec < len(sentences):
        raise ValueError(
            "duration_sec must be at least the number of scenes"
        )

    entities = list(dict.fromkeys(
        str(entity).strip()
        for entity in required_entities
        if str(entity).strip()
    ))

    base, remainder = divmod(duration_sec, len(sentences))
    scenes = []

    for index, sentence in enumerate(sentences):
        duration = base + (1 if index < remainder else 0)
        prompt = (
            f"{sentence}；"
            "保持关键实体和动作一致；"
            "画面连续自然；不添加文字或字幕。"
        )
        scenes.append(
            Scene(
                index=index,
                text=sentence,
                duration_sec=duration,
                prompt=prompt,
            )
        )

    return ArticleVideoPlan(
        article_text=article_text,
        duration_sec=duration_sec,
        language=language,
        required_entities=entities,
        scenes=scenes,
    )


def validate_article_video_plan(
    plan: ArticleVideoPlan,
    expected_scene_count: int | None = None,
) -> dict:
    scene_text = " ".join(scene.text for scene in plan.scenes)
    matched_entities = [
        entity
        for entity in plan.required_entities
        if entity in scene_text
    ]

    errors = []

    if expected_scene_count is not None:
        if len(plan.scenes) != expected_scene_count:
            errors.append("scene_count_mismatch")

    if sum(scene.duration_sec for scene in plan.scenes) != plan.duration_sec:
        errors.append("duration_sum_mismatch")

    for scene in plan.scenes:
        if not scene.text or not scene.prompt:
            errors.append("empty_scene_field")

    entity_recall = (
        len(matched_entities) / len(plan.required_entities)
        if plan.required_entities
        else 1.0
    )

    if entity_recall < 1.0:
        errors.append("required_entity_missing")

    return {
        "valid": not errors,
        "errors": errors,
        "scene_count": len(plan.scenes),
        "duration_sec": plan.duration_sec,
        "duration_sum_sec": sum(
            scene.duration_sec for scene in plan.scenes
        ),
        "required_entities": plan.required_entities,
        "matched_entities": matched_entities,
        "required_entity_recall": entity_recall,
    }
