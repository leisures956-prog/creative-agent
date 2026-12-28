from __future__ import annotations

import json

from creative_agent.contracts import (
    Artifact,
    CreativeRequest,
    CreativeResult,
    QualityReport,
)
from creative_agent.workflow.planner import CreativePlanner


def build_result(
    request: CreativeRequest,
    planner: CreativePlanner,
) -> CreativeResult:
    plan = planner.plan(request)

    duration_ok = True
    if plan.scenes and request.duration_sec is not None:
        total = round(
            sum(scene.duration_sec for scene in plan.scenes),
            3,
        )
        duration_ok = total == round(request.duration_sec, 3)

    image_ref_ok = all(
        ref in request.image_refs
        for scene in plan.scenes
        if scene.source_image_ref
        for ref in [scene.source_image_ref]
    )

    checks = {
        "plan_nonempty": bool(plan.steps),
        "duration_sum_valid": duration_ok,
        "image_ref_preserved": image_ref_ok,
        "no_fixed_demo_text": (
            "Neon Café"
            not in json.dumps(
                plan.model_dump(),
                ensure_ascii=False,
            )
        ),
    }

    passed = all(checks.values())

    artifact_type = (
        "mock_video"
        if request.output_type in {
            "image_to_video",
            "article_to_video",
        }
        else "mock_image"
    )

    return CreativeResult(
        request_id=request.request_id,
        status="SUCCEEDED" if passed else "FAILED",
        plan=plan,
        artifacts=[
            Artifact(
                artifact_id=f"mock-{request.request_id}",
                artifact_type=artifact_type,
                uri=f"mock://pending/{request.request_id}",
                metadata={
                    "provider": "deterministic_mock",
                    "real_generation": False,
                },
            )
        ],
        quality_report=QualityReport(
            passed=passed,
            checks=checks,
            errors=[] if passed else ["v1.13 contract check failed"],
        ),
    )


def main() -> None:
    planner = CreativePlanner()

    requests = [
        CreativeRequest(
            request_id="v1_13_poster",
            user_request="根据参考图生成一张宠物生活海报",
            image_refs=["data/dev/images/coco.jpg"],
            output_type="poster",
        ),
        CreativeRequest(
            request_id="v1_13_article_video",
            user_request="把文章制作成 6 秒视频",
            article_text=(
                "猫咪在沙发上休息。"
                "主人为它准备了食物。"
                "猫咪在阳光下玩耍。"
            ),
            output_type="article_to_video",
            duration_sec=6,
        ),
    ]

    results = [
        build_result(request, planner)
        for request in requests
    ]

    payload = {
        "ok": all(
            result.quality_report.passed
            for result in results
        ),
        "version": "v1.13",
        "mode": "contract_and_deterministic_planner",
        "cases": [
            {
                "request": request.model_dump(),
                "result": result.model_dump(),
            }
            for request, result in zip(requests, results)
        ],
    }

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
