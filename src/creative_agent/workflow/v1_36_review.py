"""Human review routing after video generation. No automatic release."""
import hashlib
import json
from pathlib import Path

CORE = {"subject_consistency", "action_reasonableness", "motion_naturalness",
        "deformation_free", "text_free"}


def route(record, assembled):
    dims = CORE | ({"scene_transition"} if assembled else set())
    result = dict(release_allowed=False, status="pending_human_review",
                  queue="manual_check", flags=[], reason="missing_or_invalid")
    if not isinstance(record, dict) or record.get("valid") is not True:
        return result
    raw = record.get("raw")
    try:
        obj = json.loads(raw) if isinstance(raw, str) else raw
        scores = {k: obj[k]["score"] for k in dims}
    except (ValueError, KeyError, TypeError):
        return result
    if any(type(s) is not int or s not in (0, 1) for s in scores.values()):
        return result
    flags = sorted(k for k, s in scores.items() if s == 0)
    result.update(queue="priority_review" if flags else "standard_review",
                  reason="visual_flag" if flags else "no_flag", flags=flags)
    return result


def attach_review(output, evaluate, *, assembled):
    """evaluate(path) returns a D-style record. Failures never authorize release."""
    video = output["video_artifact"]
    path = Path(video["uri"])
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    try:
        decision = route(evaluate(path), assembled)
    except Exception as exc:
        decision = route(None, assembled)
        decision["reason"] = "evaluation_error:" + type(exc).__name__
    return dict(output, review=dict(decision, sha256=digest), release_allowed=False)


class ReviewWorkflow:
    def __init__(self, workflow, evaluate, *, assembled=False):
        self.workflow, self.evaluate, self.assembled = workflow, evaluate, assembled

    def run(self, *args, **kwargs):
        result = self.workflow.run(*args, **kwargs)
        return attach_review(result, self.evaluate, assembled=self.assembled)
