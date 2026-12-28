from pathlib import Path

from creative_agent.providers.wan2_1 import WanI2VProvider


def test_build_wan_command(tmp_path: Path):
    repo_dir = tmp_path / "Wan2.1"
    model_dir = tmp_path / "model"
    image_path = tmp_path / "input.jpg"
    output_path = tmp_path / "out.mp4"

    repo_dir.mkdir()
    model_dir.mkdir()
    (repo_dir / "generate.py").write_text("", encoding="utf-8")
    image_path.write_bytes(b"fake-image")

    provider = WanI2VProvider(
        repo_dir=repo_dir,
        model_dir=model_dir,
        output_dir=tmp_path / "outputs",
    )

    command = provider.build_command(
        image_ref=str(image_path),
        prompt="猫咪在沙发上轻微呼吸",
        output_path=output_path,
        frame_num=41,
        sample_steps=20,
        seed=42,
    )

    assert "--task" in command
    assert "i2v-14B" in command
    assert "--frame_num" in command
    assert "41" in command
    assert str(image_path.resolve()) in command
    assert str(output_path.resolve()) in command
