"""Offline checks for the range and packed-layout guards."""

import unittest
from unittest.mock import patch

from audit_stock_release import SHARD_BYTES, expected_expert_layout, fetch_shard_range, validate_experts


def sample_header() -> dict:
    return {
        f"model.llm.layers.{layer}.mlp.experts.{part}": tensor
        for layer in range(24)
        for part, tensor in expected_expert_layout(nvfp4=layer < 20).items()
    }


class ReleaseMetadataTests(unittest.TestCase):
    def test_boundary_formats(self):
        formats = validate_experts(sample_header())["layer_formats"]
        self.assertEqual([formats[i] for i in (0, 19, 20, 23)], ["NVFP4", "NVFP4", "MXFP8", "MXFP8"])

    def test_missing_scale_fails(self):
        header = sample_header()
        del header["model.llm.layers.20.mlp.experts.w2_weight_scale"]
        with self.assertRaisesRegex(ValueError, "layer 20"):
            validate_experts(header)

    def test_wrong_dtype_fails(self):
        header = sample_header()
        header["model.llm.layers.19.mlp.experts.w13_weight"]["dtype"] = "BF16"
        with self.assertRaisesRegex(ValueError, "layer 19"):
            validate_experts(header)

    def test_ignored_or_wrong_range_never_reads_body(self):
        for status, headers in ((200, {}), (206, {"Content-Range": "bytes 0-7/234"})):
            with self.subTest(status=status), patch("audit_stock_release.urlopen") as open_url:
                response = open_url.return_value.__enter__.return_value
                response.status, response.headers = status, headers
                with self.assertRaisesRegex(ValueError, "exact partial content"):
                    fetch_shard_range(0, 7)
                response.read.assert_not_called()

    def test_exact_headers_with_wrong_body_length_fail(self):
        with patch("audit_stock_release.urlopen") as open_url:
            response = open_url.return_value.__enter__.return_value
            response.status = 206
            response.headers = {"Content-Range": f"bytes 0-7/{SHARD_BYTES}"}
            response.read.return_value = b"too long!"
            with self.assertRaisesRegex(ValueError, "Unexpected byte count"):
                fetch_shard_range(0, 7)
            response.read.assert_called_once_with(9)


if __name__ == "__main__":
    unittest.main()
