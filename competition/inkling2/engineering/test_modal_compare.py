import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engineering import modal_compare as launcher


class DeclarationTests(unittest.TestCase):
    def test_declaration_is_a_function_with_bounded_resources(self):
        declared = []

        def record(**kwargs):
            declared.append(kwargs)
            return lambda function: function

        with patch.object(launcher.modal.Volume, "from_name") as volume, \
                patch.object(launcher.modal.App, "function", side_effect=record), \
                patch.object(launcher.modal.App, "run", side_effect=AssertionError("cloud forbidden")):
            app, function = launcher.build_app()
        self.assertEqual(app.name, "halo-mini-ep2-compare")
        self.assertEqual(function.__name__, "run_compare")
        spec = declared[0]
        self.assertEqual((spec["gpu"], spec["cpu"], spec["memory"]), ("B200:2", 8, 65536))
        self.assertEqual((spec["timeout"], spec["startup_timeout"], spec["retries"]), (900, 1800, 0))
        self.assertEqual(spec["max_containers"], 1)
        self.assertTrue(spec["single_use_containers"])
        self.assertNotIn("secrets", spec)
        self.assertFalse(volume.call_args.kwargs.get("create_if_missing", False))

    def test_ceiling_must_cover_the_bound(self):
        bound = launcher.rate_card_cost(gpus=2, cpu_cores=8, gib=64, seconds=900)
        self.assertAlmostEqual(bound, 3.968, places=3)  # matches the smoke receipt's rate arithmetic
        with self.assertRaisesRegex(ValueError, "no --authorized-ceiling-usd"):
            launcher.require_ceiling(None, bound, "the comparison job")
        with self.assertRaisesRegex(ValueError, "does not cover"):
            launcher.require_ceiling(bound - 0.01, bound, "the comparison job")
        self.assertEqual(launcher.require_ceiling(bound, bound, "the comparison job"), bound)


class PayloadTests(unittest.TestCase):
    def test_payload_reads_code_and_pinned_inputs_from_their_own_directories(self):
        engineering = Path(__file__).parent
        data = engineering.parent / "runs" / "halo-setup-20261202"
        payload = launcher.payload_bytes(engineering, data)
        self.assertEqual(set(payload), set(launcher.PAYLOAD_FILES))
        self.assertTrue(all(payload[name] for name in payload))
        self.assertIn(b"expert_parallel_size", payload["smoke.yaml"])

    def test_a_corrupted_pinned_input_is_refused(self):
        engineering = Path(__file__).parent
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            for name in launcher.INPUT_SHA256:
                original = (engineering.parent / "runs" / "halo-setup-20261202" / name).read_bytes()
                (data / name).write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                launcher.payload_bytes(engineering, data)


if __name__ == "__main__":
    unittest.main()
