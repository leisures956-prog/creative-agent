from creative_agent.tools.contracts import ToolResult
from creative_agent.tools.mock_tools import AnalyzeImageTool
from creative_agent.workflow.runner import CreativeWorkflow


class FakeRealVideoTool:
    name = "image_to_video"

    def run(
        self,
        image_ref,
        duration_seconds=5,
        motion="slow camera push-in",
        output_format="mp4",
        prompt="",
    ):
        return ToolResult(
            tool_name=self.name,
            ok=True,
            data={
                "artifact_id": "wan-test-artifact",
                "artifact_type": "video",
                "uri": "runtime/test.mp4",
                "provider": "wan2.1-i2v-14b",
                "real_generation": True,
                "elapsed_ms": 1.0,
                "width": 720,
                "height": 544,
                "duration_sec": 2.5,
                "prompt": prompt,
            },
        )


def test_workflow_accepts_real_video_provider():
    workflow = CreativeWorkflow(
        image_tool=AnalyzeImageTool(),
        video_tool=FakeRealVideoTool(),
        enable_image_to_video=True,
    )

    result = workflow.run(
        request="根据参考图生成一段宠物生活视频",
        image_ref="runtime/input/cat.jpg",
    )

    assert result["ok"] is True
    assert result["video_artifact"]["real_generation"] is True
    assert result["video_artifact"]["provider"] == "wan2.1-i2v-14b"
    assert result["trace"][-1]["tool_name"] == "image_to_video"
