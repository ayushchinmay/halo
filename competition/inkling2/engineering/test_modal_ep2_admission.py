"""Trusted local tests only: no cloud API, no training, no billing attestation."""
import contextlib

import io

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from engineering import modal_ep2_admission as admission


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.evidence = Path(self.temp.name) / "fixture.txt"
        self.evidence.write_text("SYNTHETIC TEST FIXTURE, NOT BILLING EVIDENCE")
        self.value = {
            "operator_approved": True, "modal_identity_verified": True,
            "b200_covered": True, "saved_net_limit_verified": True,
            "provider_gross_cap_verified": True, "saved_net_spend_limit_usd": 0,
            "all_in_attempt_upper_bound_usd": 15, "provider_gross_cap_remaining_usd": 20,
            "eligible_grant_remaining_usd": 25,
            "evidence_paths": [str(self.evidence)],
        }

    def test_even_complete_looking_local_json_is_not_provider_evidence(self):
        with self.assertRaisesRegex(ValueError, "No trusted Modal billing verifier"):
            admission.validate_admission(self.value)

    def test_non_object_refused(self):
        for value in (None, [], False, "not a receipt"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                admission.validate_admission(value)

    def test_input_tampering_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            for name in admission.EXPECTED:
                (stage / name).write_text("tampered")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                admission.plan(stage)

    def test_cli_refuses_before_app_construction(self):
        with patch.object(admission, "plan", return_value={}), patch.object(admission, "build_app") as cloud:
            with patch("sys.argv", ["planner", "--launch"]):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exit_result:
                        admission.main()
            self.assertEqual(exit_result.exception.code, 2)
            admission.plan.assert_not_called()
            cloud.assert_not_called()

    def test_launch_refuses_before_reading_missing_stage_or_calling_modal(self):
        with patch.object(admission, "plan") as plan, patch.object(admission, "build_app") as cloud:
            with patch("sys.argv", ["planner", "--stage", str(self.evidence) + ".missing", "--launch"]):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exit_result:
                        admission.main()
            self.assertEqual(exit_result.exception.code, 2)
            plan.assert_not_called()
            cloud.assert_not_called()

    def test_offline_sdk_definition_without_app_run(self):
        with patch.object(admission.modal.App, "run", side_effect=AssertionError("cloud forbidden")):
            app, worker = admission.build_app()
        self.assertEqual(app.name, "halo-mini-ep2-two-step")
        self.assertTrue(worker.tag.endswith("run_smoke"))


if __name__ == "__main__":
    unittest.main()
