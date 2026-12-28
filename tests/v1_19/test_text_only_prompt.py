
from creative_agent.tools.contracts import ToolResult
from creative_agent.workflow.runner import CreativeWorkflow


class CaptureImageTool:
    def __init__(self):
        self.prompts = []

    def run(self, prompt: str, aspect_ratio: str = "16:9"):
        self.prompts.append(prompt)
        return ToolResult(
            tool_name="generate_image",
            ok=True,
            data={
                "artifact_id": "capture-image-1",
                "prompt": prompt,
                "aspect_ratio": aspect_ratio,
            },
        )


def test_text_only_request_does_not_use_mock_image_analysis():
    backend = CaptureImageTool()
    request = "生成两只虎斑猫躺在粉色沙发上的生活海报"

    workflow = CreativeWorkflow(image_generator=backend)
    result = workflow.run(request=request, image_ref=None)

    assert "analyze_image" not in result["plan"]
    assert backend.prompts == [request]
    assert "cyberpunk" not in backend.prompts[0]
    assert "purple" not in backend.prompts[0]
    assert "mock-reference" not in backend.prompts[0]
