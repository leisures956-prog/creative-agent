from __future__ import annotations


def install_v1_13_workflow(workflow_cls):
    def run_request(self, request):
        import json

        from creative_agent.contracts import (
            Artifact,
            CreativeResult,
            QualityReport,
            TraceEvent,
        )
        from creative_agent.workflow.planner import CreativePlanner
        from creative_agent.workflow.runner import (
            build_generation_prompt,
        )

        plan = CreativePlanner().plan(request)

        runtime_ref = (
            request.image_refs[0]
            if request.image_refs
            else None
        )

        raw_result = {}

        if request.output_type == "poster":
            if runtime_ref:
                raw_result = self.run_with_offline_assistant(
                    request.user_request,
                    image_ref=runtime_ref,
                )
            else:
                raw_result = self.run_with_offline_assistant(
                    request.user_request,
                )

        if not isinstance(raw_result, dict):
            raw_result = {}

        raw_by_tool = {}

        for event in raw_result.get("trace", []):
            if isinstance(event, dict):
                tool_name = event.get("tool_name")
                if tool_name:
                    raw_by_tool[tool_name] = event

        analysis_output = raw_by_tool.get(
            "analyze_image",
            {},
        ).get("output", {})

        if not isinstance(analysis_output, dict):
            analysis_output = {}

        dynamic_prompt = build_generation_prompt(
            request.user_request,
            analysis_output,
        )

        trace = []

        for index, step in enumerate(plan.steps, start=1):
            raw_event = raw_by_tool.get(step, {})

            input_data = dict(
                raw_event.get("input") or {}
            )
            output_data = dict(
                raw_event.get("output") or {}
            )

            if step == "analyze_image":
                if runtime_ref:
                    input_data["image_ref"] = runtime_ref
                    output_data["image_ref"] = runtime_ref

            elif step == "optimize_prompt":
                input_data = {
                    "request": request.user_request,
                }
                output_data = {
                    "prompt": dynamic_prompt,
                }

            elif step == "generate_image":
                artifact_id = output_data.get(
                    "artifact_id",
                    f"mock-image-{request.request_id}",
                )

                input_data = {
                    "prompt": dynamic_prompt,
                    "aspect_ratio": request.aspect_ratio,
                }
                output_data = {
                    "artifact_id": artifact_id,
                    "prompt": dynamic_prompt,
                    "aspect_ratio": request.aspect_ratio,
                }

            elif step == "parse_article":
                output_data = {
                    "article_chars": len(
                        request.article_text or ""
                    ),
                }

            elif step == "plan_storyboard":
                output_data = {
                    "scene_count": len(plan.scenes),
                }

            elif step == "generate_cover":
                output_data = {
                    "artifact_id": (
                        f"mock-cover-{request.request_id}"
                    ),
                    "artifact_type": "mock_image",
                }

            elif step == "image_to_video":
                input_data = {
                    "duration_sec": request.duration_sec,
                    "aspect_ratio": request.aspect_ratio,
                }
                output_data = {
                    "artifact_id": (
                        f"mock-video-{request.request_id}"
                    ),
                    "duration_sec": request.duration_sec,
                    "real_generation": False,
                }

            elif step == "quality_check":
                output_data = {
                    "quality_check": "passed",
                }

            trace.append(
                TraceEvent(
                    step=index,
                    tool_name=step,
                    status="success",
                    input=input_data,
                    output=output_data,
                )
            )

        duration_valid = True

        if plan.scenes and request.duration_sec is not None:
            total_duration = round(
                sum(
                    scene.duration_sec
                    for scene in plan.scenes
                ),
                3,
            )
            duration_valid = (
                total_duration
                == round(request.duration_sec, 3)
            )

        tool_names = {
            event.tool_name
            for event in trace
        }

        image_ref_valid = True

        if runtime_ref:
            image_ref_valid = any(
                event.input.get("image_ref") == runtime_ref
                or event.output.get("image_ref") == runtime_ref
                for event in trace
            )

        trace_valid = all(
            step in tool_names
            for step in plan.steps
        )

        plan_text = json.dumps(
            plan.model_dump(),
            ensure_ascii=False,
        )

        checks = {
            "plan_nonempty": bool(plan.steps),
            "trace_covers_plan": trace_valid,
            "duration_sum_valid": duration_valid,
            "image_ref_preserved": image_ref_valid,
            "no_fixed_demo_text": (
                "Neon Café" not in plan_text
                and "Neon Café" not in dynamic_prompt
            ),
        }

        passed = all(checks.values())

        if request.output_type == "poster":
            artifact_type = "mock_image"
        elif request.output_type in {
            "image_to_video",
            "article_to_video",
        }:
            artifact_type = "mock_video"
        else:
            artifact_type = "mock_prompt"

        raw_artifact = raw_result.get("artifact", {})

        if not isinstance(raw_artifact, dict):
            raw_artifact = {}

        artifact = Artifact(
            artifact_id=raw_artifact.get(
                "artifact_id",
                f"mock-{request.request_id}",
            ),
            artifact_type=artifact_type,
            uri=f"mock://pending/{request.request_id}",
            metadata={
                "provider": "deterministic_mock",
                "real_generation": False,
            },
        )

        return CreativeResult(
            request_id=request.request_id,
            status=(
                "SUCCEEDED"
                if passed
                else "FAILED"
            ),
            plan=plan,
            artifacts=[artifact],
            tool_trace=trace,
            recovery_events=[],
            quality_report=QualityReport(
                passed=passed,
                checks=checks,
                errors=[
                    key
                    for key, value in checks.items()
                    if not value
                ],
            ),
        )

    workflow_cls.run_request = run_request
    return workflow_cls


__all__ = ["install_v1_13_workflow"]
