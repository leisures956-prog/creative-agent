from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ContinuityAnchor:
    subject: str
    required_entities: tuple[str, ...] = ()
    style: str | None = None

    @classmethod
    def from_values(
        cls,
        subject: str,
        required_entities: Iterable[str] = (),
        style: str | None = None,
    ) -> "ContinuityAnchor":
        return cls(
            subject=subject.strip(),
            required_entities=tuple(
                item.strip()
                for item in required_entities
                if item and item.strip()
            ),
            style=style.strip() if style else None,
        )

    def prompt_suffix(self, previous_frame_ref: str | None = None) -> str:
        parts = [
            f"主体保持一致：{self.subject}",
        ]

        if self.required_entities:
            parts.append(
                "关键实体必须保持："
                + "、".join(self.required_entities)
            )

        if self.style:
            parts.append(f"整体风格保持一致：{self.style}")

        if previous_frame_ref:
            parts.append(f"参考上一场景末帧：{previous_frame_ref}")

        parts.append(
            "避免主体数量变化、身份变化、肢体或物体形变，"
            "不添加文字、字幕或乱码"
        )

        return "；".join(parts)


def build_continuity_prompt(
    scene_text: str,
    anchor: ContinuityAnchor,
    previous_frame_ref: str | None = None,
) -> str:
    scene_text = scene_text.strip()

    if not scene_text:
        raise ValueError("scene_text 不能为空")

    return (
        scene_text
        + "；"
        + anchor.prompt_suffix(previous_frame_ref)
        + "。"
    )
