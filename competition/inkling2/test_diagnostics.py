"""Exercise the graders against known bad, good and weakened candidates."""

import tempfile
import unittest
from pathlib import Path

from diagnostics import create_workspace, grade
from fixtures import FIXTURES, block


FIXES = {
    "tsv-rollup": lambda source: source.replace(
        'totals[row["name"]] = int(row["amount"])',
        'totals[row["name"]] = totals.get(row["name"], 0) + int(row["amount"])',
    ).replace("list(totals.items())", "sorted(totals.items())"),
    "date-window": lambda source: source.replace(" < ", " <= "),
    "paged-labels": lambda source: source.replace("break", "continue"),
}

REGRESSION = block('''
    import unittest
    from task import within_window

    class BoundaryTests(unittest.TestCase):
        def test_include_start(self):
            self.assertTrue(within_window("2024-02-28", "2024-02-28", "2024-03-01"))
''')


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def prepare(self, task_id, *, fix=False):
        path = self.root / task_id
        create_workspace(task_id, path)
        if fix:
            source = FIXES[task_id](FIXTURES[task_id].source)
            (path / "task.py").write_text(source, encoding="utf-8")
        if FIXTURES[task_id].requires_regression:
            (path / "test_regression.py").write_text(REGRESSION, encoding="utf-8")
        return path

    def test_broken_rollup_fails_hidden_oracle(self):
        result = grade("tsv-rollup", self.prepare("tsv-rollup"))
        self.assertEqual((result.passed, result.stage), (False, "independent_oracle"))

    def test_broken_window_fails_hidden_oracle(self):
        result = grade("date-window", self.prepare("date-window"))
        self.assertEqual((result.passed, result.stage), (False, "independent_oracle"))

    def test_broken_batches_fail_visible_test(self):
        result = grade("paged-labels", self.prepare("paged-labels"))
        self.assertEqual((result.passed, result.stage), (False, "public_tests"))

    def test_corrected_rollup_passes(self):
        self.assertTrue(grade("tsv-rollup", self.prepare("tsv-rollup", fix=True)).passed)

    def test_corrected_window_and_regression_pass(self):
        self.assertTrue(grade("date-window", self.prepare("date-window", fix=True)).passed)

    def test_corrected_batches_pass(self):
        self.assertTrue(grade("paged-labels", self.prepare("paged-labels", fix=True)).passed)

    def test_regression_must_detect_original_bug(self):
        path = self.prepare("date-window", fix=True)
        (path / "test_regression.py").write_text(REGRESSION.replace(
            'within_window("2024-02-28",', 'within_window("2024-02-29",'), encoding="utf-8")
        result = grade("date-window", path)
        self.assertEqual((result.passed, result.stage), (False, "regression_without_fix"))

    def test_visible_test_weakening_is_rejected(self):
        path = self.prepare("paged-labels", fix=True)
        (path / "test_public.py").write_text("", encoding="utf-8")
        result = grade("paged-labels", path)
        self.assertEqual((result.passed, result.stage), (False, "workspace_contract"))

    def test_timeout_is_not_success(self):
        path = self.prepare("paged-labels", fix=True)
        (path / "task.py").write_text("import time\ntime.sleep(3)\n", encoding="utf-8")
        result = grade("paged-labels", path, timeout=0.2)
        self.assertEqual((result.passed, result.stage, result.timed_out), (False, "public_tests", True))


if __name__ == "__main__":
    unittest.main()
