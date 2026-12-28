from __future__ import annotations

import unittest

from creative_agent.recovery import RecoveryStateMachine
from creative_agent.tools.contracts import ToolExecutionError


class RecoveryStateMachineTest(unittest.TestCase):
    def test_retryable_timeout_reaches_success(self):
        calls = {"count": 0}

        def flaky_call():
            calls["count"] += 1
            if calls["count"] == 1:
                raise ToolExecutionError("provider_timeout", "timed out", retryable=True)
            return {"artifact_id": "ok"}

        result = RecoveryStateMachine(max_attempts=2).execute("generate_image", flaky_call, {})
        self.assertTrue(result.ok)
        self.assertEqual(result.attempts, 2)
        self.assertIn("RETRY", [event.state for event in result.events])

    def test_validation_error_is_repaired(self):
        result = RecoveryStateMachine(max_attempts=2).execute(
            "image_to_video",
            lambda **kwargs: {"duration_seconds": kwargs["duration_seconds"]}
            if 1 <= kwargs["duration_seconds"] <= 10
            else (_ for _ in ()).throw(ToolExecutionError("invalid_parameter", "bad duration")),
            {"image_ref": "poster.png", "duration_seconds": 0},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.output["duration_seconds"], 1)
        self.assertIn("REPAIR", [event.state for event in result.events])

    def test_auth_error_fails_without_retry(self):
        def auth_call():
            raise ToolExecutionError("auth_error", "provider authentication failed")

        result = RecoveryStateMachine(max_attempts=3).execute("generate_image", auth_call, {})
        self.assertFalse(result.ok)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.state, "FAILED")


if __name__ == "__main__":
    unittest.main()
