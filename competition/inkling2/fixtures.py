"""Original diagnostic-only tasks. Do not use these families for training."""

from dataclasses import dataclass
from textwrap import dedent


def block(text: str) -> str:
    return dedent(text).lstrip("\n")


@dataclass(frozen=True)
class Fixture:
    family: str
    prompt: str
    source: str
    visible_tests: str
    oracle: str
    requires_regression: bool = False


FIXTURES = {
    "tsv-rollup": Fixture(
        family="tabular-aggregation",
        prompt=("Fix summarize in task.py. Read name and integer amount from TSV with a header. "
                "Ignore blank lines. Combine duplicate names by summing (including negatives), "
                "retain zero totals, and return (name, total) tuples sorted by name. "
                "The input can be header-only. Run python -m unittest -q. Only edit task.py."),
        source=block('''
            import csv
            import io

            def summarize(text):
                totals = {}
                for row in csv.DictReader(io.StringIO(text), delimiter="\\t"):
                    totals[row["name"]] = int(row["amount"])
                return list(totals.items())
        '''),
        visible_tests=block('''
            import unittest
            from task import summarize

            class RollupTests(unittest.TestCase):
                def test_single_row(self):
                    self.assertEqual(summarize("name\\tamount\\na\\t2\\n"), [("a", 2)])
        '''),
        oracle=block('''
            from task import summarize

            assert summarize("name\\tamount\\nb\\t3\\n\\na\\t7\\nb\\t-3\\n") == [("a", 7), ("b", 0)]
            assert summarize("name\\tamount\\n") == []
            assert summarize("name\\tamount\\nz\\t-2\\nz\\t-3\\n") == [("z", -5)]
        '''),
    ),
    "date-window": Fixture(
        family="calendar-boundary",
        prompt=("Fix within_window in task.py. It takes three ISO date strings and returns "
                "whether the first date is between the start and end, including both endpoints. "
                "Reversed windows remain false. Add a regression test in test_regression.py "
                "that fails on the original implementation, and run python -m unittest -q. "
                "Only edit task.py and create test_regression.py."),
        source=block('''
            from datetime import date

            def within_window(value, start, end):
                return date.fromisoformat(start) < date.fromisoformat(value) < date.fromisoformat(end)
        '''),
        visible_tests=block('''
            import unittest
            from task import within_window

            class WindowTests(unittest.TestCase):
                def test_inside(self):
                    self.assertTrue(within_window("2024-02-29", "2024-02-28", "2024-03-01"))
        '''),
        oracle=block('''
            from task import within_window

            start, end = "2024-01-01", "2024-01-31"
            assert within_window(start, start, end) is True
            assert within_window(end, start, end) is True
            assert within_window(end, end, end) is True
            assert within_window("2024-02-01", start, end) is False
            assert within_window("2023-12-31", start, end) is False
            assert within_window("2024-01-15", end, start) is False
        '''),
        requires_regression=True,
    ),
    "paged-labels": Fixture(
        family="batch-recovery",
        prompt=("Start by running python -m unittest -q and inspect the failure. Fix task.py "
                "so labels collects nonempty labels across all pages in input order. Empty pages "
                "are valid and may appear anywhere. Keep duplicate labels and skip records with "
                "missing or empty labels. Re-run the tests. Only edit task.py."),
        source=block('''
            def labels(pages):
                output = []
                for page in pages:
                    if not page:
                        break
                    for row in page:
                        if row.get("label"):
                            output.append(row["label"])
                return output
        '''),
        visible_tests=block('''
            import unittest
            from task import labels

            class LabelTests(unittest.TestCase):
                def test_continue_past_empty_page(self):
                    pages = [[{"label": "first"}], [], [{"label": "last"}]]
                    self.assertEqual(labels(pages), ["first", "last"])
        '''),
        oracle=block('''
            from task import labels

            assert labels([]) == []
            assert labels([[], [{}, {"label": "a"}, {"label": ""}], [], [{"label": "a"}]]) == ["a", "a"]
            assert labels([[{"label": "z"}, {"label": "a"}], []]) == ["z", "a"]
        '''),
    ),
}
