from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


OutputType = Literal[
    "poster",
    "image_to_video",
    "article_to_video",
    "prompt_optimization",
]


class CreativeRequest(BaseModel):
    request_id: str = Field(
        default_factory=lambda: f"req_{uuid4().hex[:12]}"
    )
    user_request: str
    image_refs: list[str] = Field(default_factory=list)
    article_text: str | None = None
    output_type: OutputType = "poster"
    duration_sec: float | None = Field(default=None, gt=0)
    aspect_ratio: str = "16:9"
    constraints: dict[str, Any] = Field(default_factory=dict)

    @field_validator("user_request")
    @classmethod
    def validate_user_request(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("user_request cannot be empty")
        return value

    @field_validator("image_refs")
    @classmethod
    def normalize_image_refs(cls, value: list[str]) -> list[str]:
        refs = [item.strip() for item in value if item and item.strip()]
        return list(dict.fromkeys(refs))

    @model_validator(mode="after")
    def validate_dependencies(self) -> "CreativeRequest":
        if self.output_type == "image_to_video" and not self.image_refs:
            raise ValueError(
                "image_to_video requires at least one image_ref"
            )

        if self.output_type == "article_to_video":
            if not self.article_text or not self.article_text.strip():
                raise ValueError(
                    "article_to_video requires article_text"
                )

        return self
