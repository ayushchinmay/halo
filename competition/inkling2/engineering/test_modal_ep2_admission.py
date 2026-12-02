"""Trusted local tests only: no cloud API, no training, no billing attestation."""
import contextlib

import datetime as dt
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
        self.now = dt.datetime(2026, 12, 2, 8, tzinfo=dt.timezone.utc)
        self.value = {
            "operator_approved": True, "modal_identity_verified": True,
            "b200_covered": True, "saved_net_limit_verified": True,
            "provider_gross_cap_verified": True, "saved_net_spend_limit_usd": 0,
            "all_in_attempt_upper_bound_usd": 15, "provider_gross_cap_remaining_usd": 20,
            "eligible_grant_remaining_usd": 25, "checked_at_utc": self.now.isoformat(),
            "grant_expires_at_utc": (self.now + dt.timedelta(days=1)).isoformat(),
            "evidence_paths": [str(self.evidence)],
        }

    def test_schema_fixture_not_a_provider_verification(self):
        admission.validate_admission(self.value, self.now)

    def test_non_object_refused(self):
        for value in (None, [], False, "not a receipt"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                admission.validate_admission(value, self.now)

    def test_each_missing_confirmation_refused(self):
        for field in ("operator_approved", "modal_identity_verified", "b200_covered",
                      "saved_net_limit_verified", "provider_gross_cap_verified"):
            with self.subTest(field=field):
                value = dict(self.value, **{field: False})
                with self.assertRaises(ValueError):
                    admission.validate_admission(value, self.now)

    def test_invalid_budget_refused(self):
        for field, value in (("saved_net_spend_limit_usd", 1),
                             ("all_in_attempt_upper_bound_usd", 0),
                             ("all_in_attempt_upper_bound_usd", 21),
                             ("all_in_attempt_upper_bound_usd", 1),
                             ("eligible_grant_remaining_usd", 19),
                             ("eligible_grant_remaining_usd", float("nan")),
                             ("eligible_grant_remaining_usd", float("inf")),
                             ("saved_net_spend_limit_usd", False)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                admission.validate_admission(dict(self.value, **{field: value}), self.now)

    def test_stale_future_naive_and_expiring_refused(self):
        for field, stamp in (("checked_at_utc", self.now - dt.timedelta(hours=2)),
                             ("checked_at_utc", self.now + dt.timedelta(minutes=1)),
                             ("checked_at_utc", self.now.replace(tzinfo=None)),
                             ("grant_expires_at_utc", self.now + dt.timedelta(minutes=10))):
            with self.subTest(field=field, stamp=stamp), self.assertRaises(ValueError):
                admission.validate_admission(dict(self.value, **{field: stamp.isoformat()}), self.now)

    def test_evidence_must_exist(self):
        self.evidence.unlink()
        with self.assertRaises(ValueError):
            admission.validate_admission(self.value, self.now)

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
            cloud.assert_not_called()

    def test_cli_missing_admission_refuses_without_receipt(self):
        output = Path(self.temp.name) / "receipt.json"
        with patch.object(admission, "plan", return_value={}), patch.object(admission, "build_app") as cloud:
            with patch("sys.argv", ["planner", "--launch", "--admission", str(self.evidence) + ".missing",
                                    "--receipt", str(output)]):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        admission.main()
            cloud.assert_not_called()
        self.assertFalse(output.exists())

    def test_offline_sdk_definition_without_app_run(self):
        with patch.object(admission.modal.App, "run", side_effect=AssertionError("cloud forbidden")):
            app, worker = admission.build_app()
        self.assertEqual(app.name, "halo-mini-ep2-two-step")
        self.assertTrue(worker.tag.endswith("run_smoke"))


if __name__ == "__main__":
    unittest.main()
