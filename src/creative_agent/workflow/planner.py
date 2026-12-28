from __future__ import annotations

import re

from creative_agent.contracts import (
    CreativeRequest,
    Scene,
    WorkflowPlan,
)


class CreativePlanner:
    """v1.13 deterministic planner.

    先使用可复现规则，后续再替换为 LLM planner。
    """

    def plan(self, request: CreativeRequest) -> WorkflowPlan:
        output_type = request.output_type

        if output_type == "poster":
            steps = []
            if request.image_refs:
                steps.append("analyze_image")
            steps.extend(
                [
                    "optimize_prompt",
                    "generate_image",
                    "quality_check",
                ]
            )
            return WorkflowPlan(
                steps=steps,
                scenes=[],
                requires_image_analysis=bool(request.image_refs),
                requires_video_generation=False,
                metadata={
                    "planner_version": "v1.13",
                    "output_type": output_type,
                },
            )

        if output_type == "image_to_video":
            steps = ["analyze_image", "optimize_prompt"]
            steps.extend(["image_to_video", "quality_check"])

            return WorkflowPlan(
                steps=steps,
                scenes=[],
                requires_image_analysis=True,
                requires_video_generation=True,
                metadata={
                    "planner_version": "v1.13",
                    "output_type": output_type,
                },
            )

        if output_type == "article_to_video":
            scenes = self._build_scenes(request)

            steps = [
                "parse_article",
                "plan_storyboard",
            ]

            if request.image_refs:
                steps.append("analyze_image")

            steps.extend(
                [
                    "generate_cover",
                    "image_to_video",
                    "quality_check",
                ]
            )

            return WorkflowPlan(
                steps=steps,
                scenes=scenes,
                requires_image_analysis=bool(request.image_refs),
                requires_video_generation=True,
                metadata={
                    "planner_version": "v1.13",
                    "output_type": output_type,
                    "scene_count": len(scenes),
                },
            )

        if output_type == "prompt_optimization":
            return WorkflowPlan(
                steps=[
                    "optimize_prompt",
                    "quality_check",
                ],
                scenes=[],
                requires_image_analysis=False,
                requires_video_generation=False,
                metadata={
                    "planner_version": "v1.13",
                    "output_type": output_type,
                },
            )

        raise ValueError(f"Unsupported output_type: {output_type}")

    def _build_scenes(
        self,
        request: CreativeRequest,
    ) -> list[Scene]:
        article = request.article_text or ""

        parts = [
            item.strip()
            for item in re.split(r"[。！？!?；;\n]+", article)
            if item.strip()
        ]

        if not parts:
            parts = [article.strip()]

        parts = parts[:8]

        total_duration = request.duration_sec
        if total_duration is None:
            total_duration = float(max(5, len(parts) * 3))

        base_duration = round(total_duration / len(parts), 3)
        scenes: list[Scene] = []

        for index, text in enumerate(parts):
            if index == len(parts) - 1:
                used = sum(scene.duration_sec for scene in scenes)
                duration = round(total_duration - used, 3)
            else:
                duration = base_duration

            source_image_ref = None
            if request.image_refs:
                source_image_ref = request.image_refs[
                    index % len(request.image_refs)
                ]

            scenes.append(
                Scene(
                    scene_id=f"scene_{index + 1:03d}",
                    duration_sec=duration,
                    narration=text,
                    visual_prompt=f"根据以下内容设计画面：{text}",
                    source_image_ref=source_image_ref,
                    transition="cut" if index == 0 else "fade",
                    caption=text,
                )
            )

        return scenes
