"""CPU checks for the post-training task generator."""

from pathlib import Path
import tempfile
import unittest

from posttrain import agentic, coding, tooluse
from posttrain.render import render


class PosttrainTest(unittest.TestCase):
    def test_tracks_and_verification(self):
        self.assertEqual(len(coding.cases()), 32)
        self.assertEqual(len(tooluse.cases()), 32)
        self.assertEqual(len(agentic.cases()), 24)
        for scenario in tooluse.cases():
            tooluse.execute(scenario)
        for scenario in agentic.cases():
            agentic.execute(scenario)

    def test_render_is_disjoint_and_discriminative(self):
        with tempfile.TemporaryDirectory() as scratch:
            receipt = render(Path(scratch) / "stage")
        self.assertEqual(receipt["train"], 66)
        self.assertEqual(receipt["dev"], 22)
        self.assertEqual(receipt["by_track"]["coding"], {"train": 24, "dev": 8})
        self.assertEqual(receipt["by_track"]["tooluse"], {"train": 24, "dev": 8})
        self.assertEqual(receipt["by_track"]["agentic"], {"train": 18, "dev": 6})


if __name__ == "__main__":
    unittest.main()
