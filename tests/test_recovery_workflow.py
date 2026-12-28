from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


PY_YAML_AVAILABLE = importlib.util.find_spec("yaml") is not None


@unittest.skipUnless(PY_YAML_AVAILABLE, "PyYAML is not installed")
class RecoveryWorkflowTest(unittest.TestCase):
    def test_image_timeout_is_recovered(self):
        result = CreativeWorkflow(max_retries=2).run_with_recovery(
            request="根据参考图生成一张宣传图",
            image_ref="reference.png",
            fail_image_first_call=True,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["artifact"]["artifact_id"], "mock-image-2")
        self.assertIn("RETRY", result["recovery"]["state_sequence"])

    def test_invalid_video_duration_is_repaired(self):
        result = CreativeWorkflow(max_retries=2).run_with_recovery(
            request="把海报做成图生视频",
            image_ref="poster.png",
            invalid_video_duration=0,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["artifact"]["duration_seconds"], 1)
        self.assertIn("REPAIR", result["recovery"]["state_sequence"])


if __name__ == "__main__":
    unittest.main()
