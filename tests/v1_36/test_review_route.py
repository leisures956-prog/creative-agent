import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from creative_agent.workflow.v1_36_review import CORE, route, ReviewWorkflow


def sample():
    return {"valid": True, "raw": {k: {"score": 1} for k in CORE}}


class TestReview(unittest.TestCase):
    def test_no_release(self):
        r = route(sample(), False)
        self.assertEqual(r["queue"], "standard_review")
        self.assertFalse(r["release_allowed"])

    def test_flag(self):
        x = sample()
        x["raw"]["deformation_free"]["score"] = 0
        self.assertEqual(route(x, False)["queue"], "priority_review")

    def test_transition(self):
        x = sample()
        self.assertEqual(route(x, True)["queue"], "manual_check")
        x["raw"]["scene_transition"] = {"score": 0}
        self.assertEqual(route(x, True)["flags"], ["scene_transition"])

    def test_invalid(self):
        for value in (True, None, "1", 2):
            x = sample()
            x["raw"]["text_free"]["score"] = value
            self.assertEqual(route(x, False)["queue"], "manual_check")
        for x in (None, {"valid": True, "raw": "{"}, {"valid": False}):
            self.assertEqual(route(x, False)["queue"], "manual_check")

    def test_wrapper(self):
        class Fake:
            def run(self, request):
                return {"video_artifact": {"uri": request}}
        with TemporaryDirectory() as d:
            p = Path(d)/"test.mp4"
            p.write_bytes(b"fixture")
            for fn, queue in [(lambda p: sample(), "standard_review"),
                              (lambda p: 1/0, "manual_check")]:
                out = ReviewWorkflow(Fake(), fn).run(str(p))
                self.assertEqual(out["review"]["queue"], queue)
                self.assertFalse(out["release_allowed"])
