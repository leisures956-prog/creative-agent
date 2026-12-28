"""Deterministic Qwen-Agent chat model for offline integration tests."""

from __future__ import annotations

import json
from typing import Iterator, List


class OfflineCreativeChatModel:
    """A tiny function-calling model with no network or API key.

    The class is created lazily so importing the project does not require
    Qwen-Agent. It follows Qwen-Agent's ``BaseChatModel`` contract and emits
    deterministic function calls for the supported creative skills.
    """

    def __new__(
        cls,
        image_ref: str = "reference-cafe.png",
        request: str = "",
    ):
        from qwen_agent.llm.base import BaseChatModel

        class _OfflineCreativeChatModel(BaseChatModel):
            def __init__(self):
                super().__init__({
                    "model": "offline-creative-mock",
                    "model_type": "offline",
                    "generate_cfg": {"use_raw_api": False},
                })
                self.call_count = 0

            @staticmethod
            def _request_text(messages, original_request: str = "") -> str:
                if original_request.strip():
                    return original_request
                for message in messages:
                    role = getattr(message, "role", None)
                    if role == "user":
                        content = str(getattr(message, "content", ""))
                        return _OfflineCreativeChatModel._strip_injected_context(content)
                    if isinstance(message, dict) and message.get("role") == "user":
                        content = str(message.get("content", ""))
                        return _OfflineCreativeChatModel._strip_injected_context(content)
                return request

            @staticmethod
            def _strip_injected_context(content: str) -> str:
                """Keep only the user request when context is appended to it."""

                markers = ("\n\n已知用户偏好：", "\n\n相关创作技能：")
                for marker in markers:
                    content = content.split(marker, 1)[0]
                return content.strip()

            def _is_prompt_request(self, text: str) -> bool:
                return any(term in text.lower() for term in ("提示词", "prompt", "改写", "优化提示"))

            def _is_video_request(self, text: str) -> bool:
                return any(term in text.lower() for term in ("视频", "图生视频", "短视频", "video", "动画"))

            @staticmethod
            def _function_name(messages) -> str | None:
                for message in reversed(messages):
                    if getattr(message, "role", None) == "function":
                        return getattr(message, "name", None)
                return None

            def _chat_with_functions(
                self,
                messages,
                functions,
                stream: bool,
                delta_stream: bool,
                generate_cfg: dict,
                lang: str,
            ):
                from qwen_agent.llm.schema import ASSISTANT, FUNCTION, FunctionCall, Message

                self.call_count += 1
                previous_tool = self._function_name(messages)
                request_text = self._request_text(messages, request)

                if previous_tool is None:
                    if self._is_prompt_request(request_text):
                        function_name = "optimize_prompt"
                        arguments = {
                            "prompt": "紫蓝色赛博朋克 Neon Café 宣传图",
                            "style": "cyberpunk",
                            "aspect_ratio": "16:9",
                        }
                    elif self._is_video_request(request_text):
                        function_name = "image_to_video"
                        arguments = {
                            "image_ref": image_ref,
                            "duration_seconds": 5,
                            "motion": "slow camera push-in",
                            "output_format": "mp4",
                        }
                    else:
                        function_name = "analyze_image"
                        arguments = {"image_ref": image_ref}
                    message = Message(
                        role=ASSISTANT,
                        content="",
                        function_call=FunctionCall(
                            name=function_name,
                            arguments=json.dumps(arguments, ensure_ascii=False),
                        ),
                        extra={"function_id": str(self.call_count)},
                    )
                elif previous_tool == "analyze_image":
                    if self._is_video_request(request_text):
                        function_name = "image_to_video"
                        arguments = {
                            "image_ref": image_ref,
                            "duration_seconds": 5,
                            "motion": "slow camera push-in",
                            "output_format": "mp4",
                        }
                    else:
                        function_name = "generate_image"
                        arguments = {
                            "prompt": "紫蓝色赛博朋克 Neon Café 宣传图",
                            "aspect_ratio": "16:9",
                        }
                    message = Message(
                        role=ASSISTANT,
                        content="",
                        function_call=FunctionCall(
                            name=function_name,
                            arguments=json.dumps(arguments, ensure_ascii=False),
                        ),
                        extra={"function_id": str(self.call_count)},
                    )
                else:
                    message = Message(
                        role=ASSISTANT,
                        content="离线 Mock Agent 已完成当前创作任务。",
                        extra={"function_id": str(self.call_count)},
                    )

                if stream:
                    return iter([[message]])
                return [message]

            def _chat_stream(self, messages, delta_stream: bool, generate_cfg: dict) -> Iterator[List]:
                return iter([])

            def _chat_no_stream(self, messages, generate_cfg: dict) -> List:
                return []

        return _OfflineCreativeChatModel()
