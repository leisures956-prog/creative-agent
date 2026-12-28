from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class GenerationError(RuntimeError):
    pass


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1)
    output_type: Literal["image", "video"]
    image_ref: str | None = None
    aspect_ratio: str = "16:9"
    duration_sec: float | None = Field(
        default=None,
        gt=0,
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt cannot be empty")
        return value

    @field_validator("aspect_ratio")
    @classmethod
    def validate_aspect_ratio(cls, value: str) -> str:
        parts = value.split(":")

        if len(parts) != 2:
            raise ValueError(
                "aspect_ratio must look like 16:9"
            )

        try:
            width = float(parts[0])
            height = float(parts[1])
        except ValueError as exc:
            raise ValueError(
                "aspect_ratio must contain numbers"
            ) from exc

        if width <= 0 or height <= 0:
            raise ValueError(
                "aspect_ratio values must be positive"
            )

        return value

    @model_validator(mode="after")
    def validate_video_fields(self):
        if self.output_type == "video":
            if not self.image_ref:
                raise ValueError(
                    "video generation requires image_ref"
                )

            if self.duration_sec is None:
                raise ValueError(
                    "video generation requires duration_sec"
                )

        return self


class GeneratedArtifact(BaseModel):
    artifact_id: str
    artifact_type: Literal["image", "video"]
    uri: str
    provider: str
    real_generation: bool
    elapsed_ms: float
    width: int
    height: int
    duration_sec: float | None = None
    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )


def _dimensions(aspect_ratio: str) -> tuple[int, int]:
    width_text, height_text = aspect_ratio.split(":")
    ratio = float(width_text) / float(height_text)

    width = 1024
    height = max(1, round(width / ratio))

    return width, height


def _artifact_id(
    provider: str,
    request: GenerationRequest,
) -> str:
    raw = "|".join(
        [
            provider,
            request.output_type,
            request.prompt,
            request.image_ref or "",
            request.aspect_ratio,
            str(request.duration_sec),
        ]
    )

    digest = hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:12]

    return f"{provider}-{digest}"


class ImageGeneratorProvider(ABC):
    provider_name = "base_image_provider"

    @abstractmethod
    def generate(
        self,
        request: GenerationRequest,
    ) -> GeneratedArtifact:
        raise NotImplementedError


class VideoGeneratorProvider(ABC):
    provider_name = "base_video_provider"

    @abstractmethod
    def generate(
        self,
        request: GenerationRequest,
    ) -> GeneratedArtifact:
        raise NotImplementedError


class MockImageGenerator(ImageGeneratorProvider):
    provider_name = "deterministic_mock_image"

    def generate(
        self,
        request: GenerationRequest,
    ) -> GeneratedArtifact:
        if request.output_type != "image":
            raise GenerationError(
                "MockImageGenerator expects output_type=image"
            )

        started = time.perf_counter()
        width, height = _dimensions(
            request.aspect_ratio
        )

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000

        return GeneratedArtifact(
            artifact_id=_artifact_id(
                self.provider_name,
                request,
            ),
            artifact_type="image",
            uri=(
                "mock://image/"
                + _artifact_id(
                    self.provider_name,
                    request,
                )
            ),
            provider=self.provider_name,
            real_generation=False,
            elapsed_ms=elapsed_ms,
            width=width,
            height=height,
            metadata={
                "mode": "deterministic",
                "prompt_length": len(request.prompt),
            },
        )


class MockVideoGenerator(VideoGeneratorProvider):
    provider_name = "deterministic_mock_video"

    def generate(
        self,
        request: GenerationRequest,
    ) -> GeneratedArtifact:
        if request.output_type != "video":
            raise GenerationError(
                "MockVideoGenerator expects output_type=video"
            )

        started = time.perf_counter()
        width, height = _dimensions(
            request.aspect_ratio
        )

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000

        artifact_id = _artifact_id(
            self.provider_name,
            request,
        )

        return GeneratedArtifact(
            artifact_id=artifact_id,
            artifact_type="video",
            uri=f"mock://video/{artifact_id}",
            provider=self.provider_name,
            real_generation=False,
            elapsed_ms=elapsed_ms,
            width=width,
            height=height,
            duration_sec=request.duration_sec,
            metadata={
                "mode": "deterministic",
                "source_image_ref": request.image_ref,
            },
        )


class LocalImageGenerator(ImageGeneratorProvider):
    provider_name = "local_image_unconfigured"

    def generate(
        self,
        request: GenerationRequest,
    ) -> GeneratedArtifact:
        raise GenerationError(
            "LocalImageGenerator is not configured yet"
        )


class LocalVideoGenerator(VideoGeneratorProvider):
    provider_name = "local_video_unconfigured"

    def generate(
        self,
        request: GenerationRequest,
    ) -> GeneratedArtifact:
        raise GenerationError(
            "LocalVideoGenerator is not configured yet"
        )
