import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.evaluation.workflow_benchmark import (
    evaluate_workflow_result,
    keyword_recall,
)


def test_keyword_recall_is_explicit_and_bounded() -> None:
    assert keyword_recall("两只猫在沙发上", ["猫", "沙发"]) == 1.0
    assert keyword_recall("两只猫", ["猫", "狗"]) == 0.5
    assert keyword_recall("任何内容", []) == 1.0


def test_evaluate_workflow_result_checks_plan_and_video() -> None:
    result = evaluate_workflow_result(
        {
            "ok": True,
            "plan": ["analyze_image", "optimize_prompt", "generate_image", "image_to_video"],
            "image_analysis": {"subject": "两只猫"},
            "artifact": {"prompt": "宠物海报：两只猫"},
            "video_artifact": {"artifact_id": "mock-video-1"},
        },
        {
            "expected_plan": ["analyze_image", "optimize_prompt", "generate_image", "image_to_video"],
            "expected_subject_keywords": ["猫"],
            "expected_prompt_keywords": ["宠物"],
            "enable_video": True,
        },
    )
    assert result["ok"] is True
    assert result["plan_match"] is True
    assert result["video_ok"] is True
    assert result["subject_keyword_recall"] == 1.0

