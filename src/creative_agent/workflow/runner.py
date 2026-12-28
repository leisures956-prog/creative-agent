from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from creative_agent.adapters.offline_mock_model import OfflineCreativeChatModel
from creative_agent.adapters.qwen_agent_adapter import QwenAgentAdapter
from creative_agent.memory import MemoryRetriever, SQLiteMemoryStore
from creative_agent.recovery import RecoveryStateMachine
from creative_agent.skills import SkillRouter
from creative_agent.tools.contracts import ToolExecutionError, ToolResult
from creative_agent.tools.mock_tools import (
    AnalyzeImageTool,
    GenerateImageTool,
    ImageToVideoTool,
    OptimizePromptTool,
)
from creative_agent.tools.qwen_tools import build_qwen_tools


@dataclass
class TraceEvent:
    step: int
    tool_name: str
    status: str
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    message: str | None = None
    attempts: int = 1
    elapsed_ms: float = 0.0


def build_generation_prompt(request: str, image_analysis: dict[str, Any]) -> str:
    """Build a generation prompt from the user's request and VLM analysis.

    The original baseline only appended style and colors.  Keeping the
    subject and composition in a separate, explicit context block prevents a
    fixed demo request from being mistaken for the image content.
    """

    request_text = request.strip()
    context: list[str] = []

    subject = str(image_analysis.get("subject", "")).strip()
    if subject:
        context.append(f"主体={subject}")

    style = str(image_analysis.get("style", "")).strip()
    if style:
        context.append(f"风格={style}")

    colors = image_analysis.get("colors", [])
    if isinstance(colors, str):
        colors = [colors]
    colors = [str(color).strip() for color in colors if str(color).strip()]
    if colors:
        context.append(f"颜色={','.join(colors)}")

    composition = str(image_analysis.get("composition", "")).strip()
    if composition:
        context.append(f"构图={composition}")

    text_values = image_analysis.get("text", [])
    if isinstance(text_values, str):
        text_values = [text_values]
    text_values = [str(value).strip() for value in text_values if str(value).strip()]
    if text_values:
        context.append(f"图片文字={','.join(text_values)}")

    if not request_text:
        request_text = "根据参考图生成一张与图片内容一致的创作图"
    if not context:
        return request_text
    return f"{request_text}；参考图信息：" + "；".join(context)


class CreativeWorkflow:
    def __init__(
        self,
        max_retries: int = 2,
        memory_retriever: MemoryRetriever | None = None,
        skill_router: SkillRouter | None = None,
        image_tool: Any | None = None,
        enable_prompt_optimization: bool = False,
        enable_image_to_video: bool = False,
        video_tool: Any | None = None,
        image_generator: Any | None = None,
    ):
        self.max_retries = max_retries
        self.planner = QwenAgentAdapter()
        self.memory_retriever = memory_retriever
        self.skill_router = skill_router
        self.image_tool = image_tool
        self.enable_prompt_optimization = enable_prompt_optimization
        self.enable_image_to_video = enable_image_to_video
        self.video_tool = video_tool
        self.image_generator = image_generator

    def run(self, request: str, image_ref: str | None = None, fail_image_first_call: bool = False) -> dict[str, Any]:
        image_tool = self.image_tool or AnalyzeImageTool()
        generate_tool = self.image_generator or GenerateImageTool(fail_first_call=fail_image_first_call)
        prompt_tool = OptimizePromptTool()
        video_tool = self.video_tool or ImageToVideoTool()
        trace: list[TraceEvent] = []
        plan = self.planner.plan(request)
        if self.enable_prompt_optimization and "generate_image" in plan:
            generate_index = plan.index("generate_image")
            plan = plan[:generate_index] + ["optimize_prompt"] + plan[generate_index:]
        if self.enable_image_to_video and "generate_image" in plan and "image_to_video" not in plan:
            plan = plan + ["image_to_video"]
        if not image_ref and "analyze_image" in plan:
            plan = [step for step in plan if step != "analyze_image"]

        image_analysis: dict[str, Any] = {}

        if "analyze_image" in plan:
            image_analysis = self._call_with_retry(
                tool_name="analyze_image",
                fn=lambda: image_tool.run(image_ref or "mock-reference.png"),
                trace=trace,
                input_data={"image_ref": image_ref or "mock-reference.png"},
            )

        prompt = build_generation_prompt(request, image_analysis)
        optimized_prompt: dict[str, Any] = {}
        if "optimize_prompt" in plan:
            optimized_prompt = self._call_with_retry(
                tool_name="optimize_prompt",
                fn=lambda: prompt_tool.run(
                    prompt=prompt,
                    style=str(image_analysis.get("style", "")),
                    aspect_ratio="16:9",
                ),
                trace=trace,
                input_data={
                    "prompt": prompt,
                    "style": str(image_analysis.get("style", "")),
                    "aspect_ratio": "16:9",
                },
            )
            prompt = optimized_prompt.get("optimized_prompt", prompt)

        artifact = self._call_with_retry(
            tool_name="generate_image",
            fn=lambda: generate_tool.run(prompt=prompt),
            trace=trace,
            input_data={"prompt": prompt, "aspect_ratio": "16:9"},
        )
        video_artifact: dict[str, Any] = {}
        if "image_to_video" in plan:
            if self.video_tool is not None:
                video_image_ref = image_ref or str(
                    artifact.get("uri")
                    or artifact.get("artifact_id", "")
                )
                video_call = lambda: video_tool.run(
                    image_ref=video_image_ref,
                    duration_seconds=5,
                    motion="slow camera push-in",
                    output_format="mp4",
                    prompt=prompt,
                )
            else:
                video_image_ref = str(
                    artifact.get("artifact_id", "")
                )
                video_call = lambda: video_tool.run(
                    image_ref=video_image_ref,
                    duration_seconds=5,
                    motion="slow camera push-in",
                    output_format="mp4",
                )

            video_artifact = self._call_with_retry(
                tool_name="image_to_video",
                fn=video_call,
                trace=trace,
                input_data={
                    "image_ref": video_image_ref,
                    "duration_seconds": 5,
                    "motion": "slow camera push-in",
                    "output_format": "mp4",
                },
            )

        if self.image_tool is not None and self.enable_prompt_optimization and self.enable_image_to_video:
            mode = (
                "real_vlm_analysis+deterministic_plan+prompt_optimization+"
                "mock_image_generation+mock_video_generation"
            )
        elif self.image_tool is not None and self.enable_prompt_optimization:
            mode = "real_vlm_analysis+deterministic_plan+prompt_optimization+mock_generation"
        elif self.image_tool is not None:
            mode = "real_vlm_analysis+deterministic_plan+mock_generation"
        else:
            mode = "deterministic_baseline"

        return {
            "ok": True,
            "mode": mode,
            "request": request,
            "image_analysis": image_analysis,
            "prompt_optimization": optimized_prompt,
            "plan": plan,
            "artifact": artifact,
            "video_artifact": video_artifact,
            "trace": [asdict(event) for event in trace],
        }

    def run_with_recovery(
        self,
        request: str,
        image_ref: str | None = None,
        fail_image_first_call: bool = False,
        fail_video_first_call: bool = False,
        invalid_video_duration: int | None = None,
    ) -> dict[str, Any]:
        """Run a local workflow through the bounded recovery state machine.

        This path is intentionally provider-independent. It provides a
        reproducible fault-injection baseline before wrapping the same
        recovery policy around a real remote tool provider.
        """

        router = self.skill_router or SkillRouter()
        skill_matches = router.route(request, top_k=3)
        top_skill = skill_matches[0].skill.name if skill_matches else ""
        if top_skill == "prompt_optimization":
            plan = ["optimize_prompt"]
        elif top_skill == "video_generation":
            plan = ["image_to_video"]
        else:
            plan = self.planner.plan(request)

        image_backend = self.image_tool or AnalyzeImageTool()
        generate_backend = GenerateImageTool(fail_first_call=fail_image_first_call)
        prompt_backend = OptimizePromptTool()
        video_backend = ImageToVideoTool(fail_first_call=fail_video_first_call)
        machine = RecoveryStateMachine(max_attempts=self.max_retries + 1)
        resolved_image_ref = image_ref or "mock-reference.png"
        tool_results: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        image_analysis: dict[str, Any] = {}
        artifact: dict[str, Any] = {}

        def execute(tool_name: str, call, params: dict[str, Any]) -> dict[str, Any] | None:
            result = machine.execute(tool_name, call, params)
            serialized = result.to_dict()
            tool_results.append(serialized)
            trace.extend(serialized["events"])
            if not result.ok:
                return None
            return result.output

        if "analyze_image" in plan:
            output = execute(
                "analyze_image",
                image_backend.run,
                {"image_ref": resolved_image_ref},
            )
            if output is None:
                return self._recovery_response(
                    request, plan, skill_matches, artifact, trace, tool_results, ok=False
                )
            image_analysis = output

        if plan == ["optimize_prompt"]:
            output = execute(
                "optimize_prompt",
                prompt_backend.run,
                {
                    "prompt": request,
                    "style": image_analysis.get("style", ""),
                    "aspect_ratio": "16:9",
                },
            )
            if output is None:
                return self._recovery_response(
                    request, plan, skill_matches, artifact, trace, tool_results, ok=False
                )
            artifact = output
        elif plan == ["image_to_video"]:
            output = execute(
                "image_to_video",
                video_backend.run,
                {
                    "image_ref": resolved_image_ref,
                    "duration_seconds": 5 if invalid_video_duration is None else invalid_video_duration,
                    "motion": "slow camera push-in",
                    "output_format": "mp4",
                },
            )
            if output is None:
                return self._recovery_response(
                    request, plan, skill_matches, artifact, trace, tool_results, ok=False
                )
            artifact = output
        else:
            prompt = build_generation_prompt(request, image_analysis)
            output = execute(
                "generate_image",
                generate_backend.run,
                {"prompt": prompt, "aspect_ratio": "16:9"},
            )
            if output is None:
                return self._recovery_response(
                    request, plan, skill_matches, artifact, trace, tool_results, ok=False
                )
            artifact = output

        return self._recovery_response(
            request, plan, skill_matches, artifact, trace, tool_results, ok=True
        )

    @staticmethod
    def _recovery_response(
        request: str,
        plan: list[str],
        skill_matches,
        artifact: dict[str, Any],
        trace: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
        *,
        ok: bool,
    ) -> dict[str, Any]:
        return {
            "ok": ok,
            "mode": "recovery_state_machine",
            "request": request,
            "plan": plan,
            "artifact": artifact,
            "trace": trace,
            "skills": {
                "matches": [match.to_dict() for match in skill_matches],
                "injected_text": SkillRouter.format_matches(skill_matches),
            },
            "recovery": {
                "tool_results": tool_results,
                "state_sequence": [event["state"] for event in trace],
            },
        }

    def run_with_offline_assistant(
        self,
        request: str,
        image_ref: str | None = None,
        user_id: str = "default-user",
        memory_retriever: MemoryRetriever | None = None,
        fail_image_first_call: bool = False,
        fail_video_first_call: bool = False,
        enable_recovery: bool = False,
    ) -> dict[str, Any]:
        """Run the same workflow through Qwen-Agent without a network call.

        The deterministic ChatModel emits real Qwen-Agent function calls. This
        path is intentionally separate from :meth:`run`, so the original
        baseline remains available for comparison and regression tests.
        """

        resolved_image_ref = image_ref or "reference-cafe.png"
        retriever = memory_retriever or self.memory_retriever
        owned_store: SQLiteMemoryStore | None = None
        if retriever is None:
            owned_store = SQLiteMemoryStore(":memory:")
            retriever = MemoryRetriever(owned_store)

        saved_preferences = retriever.remember_request(user_id, request)
        memory_context = retriever.build_context(user_id, request)
        memory_text = retriever.format_context(memory_context)
        active_skill_router = self.skill_router or SkillRouter()
        skill_matches = active_skill_router.route(request, top_k=3)
        skill_text = active_skill_router.format_matches(skill_matches)
        agent_request = request
        if memory_text:
            agent_request = f"{request}\n\n已知用户偏好：\n{memory_text}"
        if skill_text:
            agent_request = f"{agent_request}\n\n{skill_text}"

        tools = build_qwen_tools(
            image_backend=AnalyzeImageTool(),
            generate_backend=GenerateImageTool(fail_first_call=fail_image_first_call),
            prompt_backend=OptimizePromptTool(),
            video_backend=ImageToVideoTool(fail_first_call=fail_video_first_call),
            image_ref_override=resolved_image_ref,
            enable_recovery=enable_recovery,
            recovery_max_attempts=self.max_retries + 1,
        )
        assistant = QwenAgentAdapter(
            llm=OfflineCreativeChatModel(
                image_ref=resolved_image_ref,
                # The model uses the raw user request for deterministic intent
                # selection. Memory and Skill text are execution context, not
                # additional user intent, so they must not affect routing.
                request=request,
            ),
        ).build_assistant(tools=tools)

        snapshots = list(assistant.run(
            messages=[{"role": "user", "content": agent_request}],
            lang="zh",
        ))
        final_snapshot = snapshots[-1] if snapshots else []
        trace, artifact = self._trace_from_agent_messages(final_snapshot)

        retriever.remember_response("离线 Mock Agent 已完成当前创作任务。")
        if owned_store is not None:
            owned_store.close()

        recovery_records = {
            tool.name: getattr(tool, "last_recovery", None)
            for tool in tools
            if getattr(tool, "last_recovery", None) is not None
        }

        return {
            "ok": bool(artifact),
            "mode": "offline_assistant",
            "plan": [event["tool_name"] for event in trace],
            "artifact": artifact,
            "trace": trace,
            "assistant_snapshot_count": len(snapshots),
            "memory": {
                "user_id": user_id,
                "saved_preferences": saved_preferences,
                "context": memory_context,
                "injected_text": memory_text,
            },
            "skills": {
                "matches": [match.to_dict() for match in skill_matches],
                "injected_text": skill_text,
            },
            "recovery": {
                "enabled": enable_recovery,
                "tools": recovery_records,
            },
        }

    @staticmethod
    def _trace_from_agent_messages(messages: list[dict]) -> tuple[list[dict], dict[str, Any]]:
        """Convert a cumulative Qwen-Agent response into the project trace."""

        trace: list[dict] = []
        artifact: dict[str, Any] = {}
        pending_calls: dict[str, dict[str, Any]] = {}

        for message in messages:
            role = message.get("role")
            if role == "assistant" and message.get("function_call"):
                function_call = message["function_call"]
                name = function_call.get("name", "unknown")
                try:
                    input_data = json.loads(function_call.get("arguments", "{}"))
                except (TypeError, json.JSONDecodeError):
                    input_data = {"raw_arguments": function_call.get("arguments", "")}
                pending_calls[name] = input_data

            if role == "function":
                name = message.get("name", "unknown")
                raw_output = message.get("content", "")
                try:
                    output = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
                    if not isinstance(output, dict):
                        output = {"value": output}
                    status = "success"
                    error_type = None
                    error_message = None
                except (TypeError, json.JSONDecodeError):
                    output = {}
                    status = "failed"
                    error_type = "tool_result_not_json"
                    error_message = str(raw_output)

                event = {
                    "step": len(trace) + 1,
                    "tool_name": name,
                    "status": status,
                    "input": pending_calls.pop(name, {}),
                    "output": output,
                    "error_type": error_type,
                    "message": error_message,
                    "attempts": 1,
                    "elapsed_ms": 0.0,
                }
                trace.append(event)
                if name in {"generate_image", "image_to_video", "optimize_prompt"} and status == "success":
                    artifact = output

        return trace, artifact

    def _call_with_retry(self, tool_name: str, fn, trace: list[TraceEvent], input_data: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        attempts = 0
        while True:
            attempts += 1
            try:
                result: ToolResult = fn()
                elapsed_ms = (time.perf_counter() - started) * 1000
                trace.append(
                    TraceEvent(
                        step=len(trace) + 1,
                        tool_name=tool_name,
                        status="success",
                        input=input_data,
                        output=result.data,
                        attempts=attempts,
                        elapsed_ms=elapsed_ms,
                    )
                )
                return result.data
            except ToolExecutionError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000
                retryable = exc.retryable and attempts <= self.max_retries
                trace.append(
                    TraceEvent(
                        step=len(trace) + 1,
                        tool_name=tool_name,
                        status="retrying" if retryable else "failed",
                        input=input_data,
                        error_type=exc.error_type,
                        message=exc.message,
                        attempts=attempts,
                        elapsed_ms=elapsed_ms,
                    )
                )
                if not retryable:
                    raise

from creative_agent.workflow.v1_13_integration import (
    install_v1_13_workflow,
)

install_v1_13_workflow(CreativeWorkflow)
