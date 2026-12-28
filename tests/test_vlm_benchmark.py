from __future__ import annotations

from creative_agent.evaluation.vlm_benchmark import (
    has_nonempty_value,
    is_valid_analysis,
    percentile,
)


def test_vlm_analysis_schema() -> None:
    assert is_valid_analysis(
        {
            "subject": "dog",
            "style": "photo",
            "colors": ["blue"],
            "composition": "center",
            "text": [],
        }
    )


def test_vlm_analysis_schema_rejects_missing_field() -> None:
    assert not is_valid_analysis({"subject": "dog"})


def test_vlm_percentile_and_nonempty() -> None:
    assert percentile([10.0, 20.0, 30.0], 0.5) == 20.0
    assert has_nonempty_value(["", "blue"])
    assert not has_nonempty_value(["", " "])

