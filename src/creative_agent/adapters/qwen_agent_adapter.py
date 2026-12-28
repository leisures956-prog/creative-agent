from __future__ import annotations


class QwenAgentAdapter:
    """Small boundary around Qwen-Agent.

    The default path is deterministic so tests do not need an API key.  When
    an LLM configuration is supplied, :meth:`build_assistant` constructs a
    real Qwen-Agent ``Assistant`` with this project's custom tools.
    """

    def __init__(self, llm_cfg: dict | None = None, llm=None):
        self.llm_cfg = llm_cfg
        self.llm = llm

    def plan(self, request: str) -> list[str]:
        if "参考图" in request or "图片" in request:
            return ["analyze_image", "generate_image"]
        return ["generate_image"]

    def build_assistant(self, tools=None):
        """Build a Qwen-Agent Assistant for an explicitly configured model.

        This method does not make a network request by itself.  The model is
        contacted only when the caller consumes ``assistant.run(...)``.
        """

        if self.llm is None and not self.llm_cfg:
            raise ValueError("llm_cfg or llm is required to build a Qwen-Agent Assistant")

        from qwen_agent.agents import Assistant

        from creative_agent.tools.qwen_tools import build_qwen_tools

        if tools is None:
            tools = build_qwen_tools()

        return Assistant(
            llm=self.llm if self.llm is not None else self.llm_cfg,
            function_list=tools,
            system_message=(
                "你是一个可靠的多模态创作助手。"
                "需要参考图片时调用 analyze_image，优化提示词时调用 optimize_prompt，"
                "生成宣传图时调用 generate_image，根据图片生成视频时调用 image_to_video。"
            ),
        )
