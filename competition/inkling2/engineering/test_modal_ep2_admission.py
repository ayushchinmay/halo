"""Trusted local tests: arithmetic, refusals and the SDK declaration. No cloud call is made."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from engineering import modal_ep2_admission as admission


class RateCardTests(unittest.TestCase):
    def test_ceiling_matches_the_published_rates(self):
        # 2 B200 + 8 cores + 64 GiB for one second, from the rate card recorded in the module.
        per_second = 2 * 0.002081 + 8 * 0.0000131 + 64 * 0.00000222
        self.assertAlmostEqual(admission.rate_card_cost(gpus=2, cpu_cores=8, gib=64, seconds=1), per_second)
        self.assertAlmostEqual(admission.rate_card_cost(gpus=2, cpu_cores=8, gib=64, seconds=1800),
                               1800 * per_second, places=6)

    def test_cpu_only_phase_is_cheap_and_monotonic(self):
        for seconds in (1, 60, 900):
            cpu = admission.rate_card_cost(gpus=0, cpu_cores=4, gib=16, seconds=seconds)
            gpu = admission.rate_card_cost(gpus=2, cpu_cores=8, gib=64, seconds=seconds)
            self.assertLess(cpu, gpu)
        self.assertLess(admission.rate_card_cost(gpus=0, cpu_cores=4, gib=16, seconds=900), 0.10)

    def test_invalid_allocations_refused(self):
        for kwargs in ({"gpus": -1, "cpu_cores": 8, "gib": 64, "seconds": 10},
                       {"gpus": 2, "cpu_cores": 8, "gib": 64, "seconds": 0},
                       {"gpus": 2, "cpu_cores": -1, "gib": 64, "seconds": 10}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                admission.rate_card_cost(**kwargs)


class CeilingTests(unittest.TestCase):
    def test_absent_ceiling_refused(self):
        with self.assertRaisesRegex(ValueError, "no --authorized-ceiling-usd"):
            admission.require_ceiling(None, 1.0, "the prefetch phase")

    def test_nonfinite_or_bool_refused(self):
        for value in (float("nan"), float("inf"), True, "5"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite number"):
                admission.require_ceiling(value, 1.0, "phase")

    def test_ceiling_below_bound_refused(self):
        with self.assertRaisesRegex(ValueError, "does not cover the computed bound"):
            admission.require_ceiling(3.0, 3.97, "the smoke phase")

    def test_ceiling_at_or_above_bound_accepted(self):
        self.assertEqual(admission.require_ceiling(4.0, 3.97, "phase"), 4.0)
        self.assertEqual(admission.require_ceiling(3.97, 3.97, "phase"), 3.97)


class PlanTests(unittest.TestCase):
    def test_plan_reports_bounds_and_provenance_without_claiming_cost(self):
        planned = admission.plan(gpu_seconds=1800, prefetch_seconds=900)
        self.assertAlmostEqual(planned["combined_ceiling_usd"],
                               planned["gpu_phase"]["ceiling_usd"] + planned["prefetch_phase"]["ceiling_usd"],
                               places=4)
        self.assertAlmostEqual(planned["gpu_phase"]["ceiling_usd"], 7.936, places=3)
        self.assertLess(planned["prefetch_phase"]["ceiling_usd"], 0.10)
        self.assertEqual(planned["rate_card"]["source"], "https://modal.com/pricing")
        self.assertFalse(planned["training_complete"])
        self.assertIn("storage", planned["excluded"])
        self.assertIsNone(planned["prefetch_phase"]["gpu"])

    def test_inputs_refuse_tampered_stage_and_include_the_observer(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            (stage / "smoke.yaml").write_text("not the pinned file")
            (stage / "serialization-only.jsonl").write_text("x")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                admission.inputs(stage)
        payload = admission.inputs(Path("runs/halo-setup-20261202"))
        self.assertEqual(set(payload), {"smoke.yaml", "serialization-only.jsonl", "audit_halo_sft.py", "inside.sh"})
        self.assertIn(b'REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"', payload["audit_halo_sft.py"])


class IntegrityClaimTests(unittest.TestCase):
    @staticmethod
    def rows(step, digest):
        return [{"rank": r, "optimizer_step": step, "frozen_unchanged": True,
                 "loaded_base_revision_verified": True, "adapter_file_sha256": digest} for r in (0, 1)]

    def record(self, step, digest):
        return {"phase": "x", "ranks": self.rows(step, digest)}

    def test_accepts_a_moved_adapter_with_intact_frozen_banks(self):
        self.assertTrue(admission.integrity_claim(self.record(1, "aa"), self.record(2, "bb"), 0))

    def test_rejects_an_adapter_that_did_not_move(self):
        self.assertFalse(admission.integrity_claim(self.record(1, "aa"), self.record(2, "aa"), 0))

    def test_rejects_changed_frozen_banks_or_unverified_base(self):
        mutated = self.record(2, "bb")
        mutated["ranks"][1]["frozen_unchanged"] = False
        self.assertFalse(admission.integrity_claim(self.record(1, "aa"), mutated, 0))
        unverified = self.record(2, "bb")
        unverified["ranks"][0]["loaded_base_revision_verified"] = False
        self.assertFalse(admission.integrity_claim(self.record(1, "aa"), unverified, 0))

    def test_rejects_wrong_step_missing_rank_disagreement_or_failed_exit(self):
        self.assertFalse(admission.integrity_claim(self.record(1, "aa"), self.record(1, "bb"), 0))
        short = self.record(2, "bb"); short["ranks"].pop()
        self.assertFalse(admission.integrity_claim(self.record(1, "aa"), short, 0))
        split = self.record(2, "bb"); split["ranks"][1]["adapter_file_sha256"] = "cc"
        self.assertFalse(admission.integrity_claim(self.record(1, "aa"), split, 0))
        self.assertFalse(admission.integrity_claim(self.record(1, "aa"), self.record(2, "bb"), 1))
        self.assertFalse(admission.integrity_claim(None, self.record(2, "bb"), 0))


class DeclarationTests(unittest.TestCase):
    def test_image_builder_is_pinned_to_a_client_supported_version(self):
        import os
        self.assertEqual(os.environ["MODAL_IMAGE_BUILDER_VERSION"], "2025.06")
        self.assertIn(os.environ["MODAL_IMAGE_BUILDER_VERSION"], admission.BUILDERS)

    def test_declaration_captures_bounded_resources_without_a_cloud_call(self):
        declared = []

        def record(**kwargs):
            declared.append(kwargs)
            return lambda function: function

        with patch.object(admission.modal.Volume, "from_name") as volume, \
                patch.object(admission.modal.App, "function", side_effect=record), \
                patch.object(admission.modal.App, "run", side_effect=AssertionError("cloud forbidden")):
            app, prefetch, smoke = admission.build_app(gpu_seconds=1800, prefetch_seconds=900)
        self.assertEqual(app.name, "halo-mini-ep2-two-step")
        self.assertTrue(prefetch.__name__ == "prefetch" and smoke.__name__ == "run_smoke")
        self.assertFalse(volume.call_args.kwargs["create_if_missing"])
        self.assertEqual(volume.call_args.kwargs["version"], 2)
        prefetch_spec, smoke_spec = declared
        self.assertNotIn("gpu", prefetch_spec)
        self.assertEqual(prefetch_spec["startup_timeout"], 1800)  # first pull of a 45 GB image
        self.assertEqual((prefetch_spec["cpu"], prefetch_spec["timeout"], prefetch_spec["retries"]), (4, 900, 0))
        self.assertEqual((smoke_spec["gpu"], smoke_spec["cpu"], smoke_spec["memory"]), ("B200:2", (8, 8), (65536, 65536)))
        self.assertEqual((smoke_spec["timeout"], smoke_spec["retries"], smoke_spec["max_containers"]), (1800, 0, 1))
        for spec in declared:
            self.assertTrue(spec["single_use_containers"])
            self.assertNotIn("secrets", spec)

    def test_receipt_is_not_overwritten_and_updates_require_a_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            with self.assertRaisesRegex(ValueError, "never claimed"):
                admission.update_receipt(path, {"status": "app_started"})
            admission.write_receipt(path, {"status": "starting"})
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                admission.write_receipt(path, {"status": "again"})
            admission.update_receipt(path, {"status": "app_started", "modal_app_id": "ap-test"})
            self.assertEqual(json.loads(path.read_text()), {"status": "app_started", "modal_app_id": "ap-test"})


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.receipt = Path(self.temp.name) / "receipt.json"

    def run_cli(self, *extra):
        argv = ["launcher", "--stage", "runs/halo-setup-20261202", "--receipt", str(self.receipt), *extra]
        with patch("sys.argv", argv), patch.object(admission, "build_app") as cloud, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return admission.main(), cloud
            except SystemExit as exit_result:
                return exit_result, cloud

    def test_plan_only_makes_no_cloud_call(self):
        argv = ["launcher", "--stage", "runs/halo-setup-20261202"]
        with patch("sys.argv", argv), patch.object(admission, "build_app") as cloud, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(admission.main(), 0)
        cloud.assert_not_called()

    def test_prefetch_without_ceiling_refuses_before_any_app(self):
        result, cloud = self.run_cli("--prefetch")
        self.assertIsInstance(result, SystemExit)
        self.assertEqual(result.code, 2)
        cloud.assert_not_called()
        self.assertFalse(self.receipt.exists())

    def test_prefetch_with_insufficient_ceiling_refuses(self):
        result, cloud = self.run_cli("--prefetch", "--authorized-ceiling-usd", "0.001")
        self.assertIsInstance(result, SystemExit)
        self.assertEqual(result.code, 2)
        cloud.assert_not_called()

    def test_run_smoke_with_insufficient_ceiling_refuses(self):
        result, cloud = self.run_cli("--run-smoke", "--authorized-ceiling-usd", "1.00")
        self.assertIsInstance(result, SystemExit)
        self.assertEqual(result.code, 2)
        cloud.assert_not_called()

    def test_receipt_is_required_for_any_spend(self):
        argv = ["launcher", "--stage", "runs/halo-setup-20261202", "--prefetch",
                "--authorized-ceiling-usd", "1.00"]
        with patch("sys.argv", argv), patch.object(admission, "build_app") as cloud, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exit_result:
                admission.main()
        self.assertEqual(exit_result.exception.code, 2)
        cloud.assert_not_called()


if __name__ == "__main__":
    unittest.main()
