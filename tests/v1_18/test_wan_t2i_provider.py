
from pathlib import Path

from creative_agent.providers.generation import GeneratedArtifact
from creative_agent.providers.wan2_1_t2i import WanT2IProvider
from creative_agent.tools.wan_t2i_tools import WanT2ITool


def test_build_command(tmp_path: Path):
    provider = WanT2IProvider(
        repo_dir=tmp_path / "Wan2.1",
        model_dir=tmp_path / "model",
        output_dir=tmp_path / "out",
        python_executable="/usr/bin/python",
    )

    command = provider.build_command(
        prompt="两只猫躺在粉色沙发上",
        output_path=tmp_path / "out.png",
        seed=7,
        sample_steps=10,
    )

    assert "--task" in command
    assert "t2i-14B" in command
    assert "--prompt" in command
    assert "两只猫躺在粉色沙发上" in command
    assert "--sample_steps" in command


class FakeProvider:
    provider_name = "fake-wan-t2i"

    def generate(self, request):
        return GeneratedArtifact(
            artifact_id="fake-image-1",
            artifact_type="image",
            uri="mock://image/fake-image-1",
            provider=self.provider_name,
            real_generation=True,
            elapsed_ms=1.0,
            width=1024,
            height=1024,
            duration_sec=None,
            metadata={"mode": "test"},
        )


def test_tool_serializes_artifact():
    tool = WanT2ITool(FakeProvider())
    result = tool.run("两只猫躺在粉色沙发上")

    assert result.ok is True
    assert result.data["real_generation"] is True
    assert result.data["provider"] == "fake-wan-t2i"
