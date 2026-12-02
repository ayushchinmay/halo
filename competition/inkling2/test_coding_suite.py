"""CPU checks for the executable coding suite: discrimination, sandbox and loop."""

import json
from pathlib import Path
import tempfile
import unittest

from coding_eval.runner import grade_task, run_task
from coding_eval.tasks import TASKS
from coding_eval.tools import execute


def write_files(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


class CodingSuiteTest(unittest.TestCase):
    def test_every_task_discriminates(self):
        with tempfile.TemporaryDirectory() as scratch:
            base = Path(scratch)
            for task in TASKS:
                initial = base / f"{task.id}-initial"
                initial.mkdir()
                write_files(initial, task.files)
                before = grade_task(task, initial, base / f"{task.id}-before")
                if task.abstain:
                    self.assertTrue(before["hidden_pass"], f"{task.id}: accepted state must pass")
                else:
                    self.assertFalse(before["hidden_pass"], f"{task.id}: must fail before work")
                solved = base / f"{task.id}-solved"
                solved.mkdir()
                write_files(solved, task.files)
                write_files(solved, task.solution)
                after = grade_task(task, solved, base / f"{task.id}-after")
                self.assertTrue(after["hidden_pass"], f"{task.id}: solution must pass\n{after['hidden_output']}")

    def test_tools_enforce_the_sandbox(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "a.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
            missing = execute(root, "write_file", {"path": "src/new.py", "content": "y = 2\n"})
            self.assertTrue(missing.error)
            self.assertIn("make_dir", missing.observation["error"])
            ambiguous = execute(root, "edit_file", {"path": "a.py", "old_string": "x = 1\n",
                                                    "new_string": "x = 2\n"})
            self.assertTrue(ambiguous.error)
            self.assertIn("2 times", ambiguous.observation["error"])
            escape = execute(root, "read_file", {"path": "../etc/passwd"})
            self.assertTrue(escape.error)
            self.assertFalse(execute(root, "make_dir", {"path": "src"}).error)
            self.assertFalse(execute(root, "write_file",
                                     {"path": "src/new.py", "content": "y = 2\n"}).error)
            self.assertEqual((root / "src/new.py").read_text(), "y = 2\n")

    def test_scripted_repair_episode_grades(self):
        def call(call_id, name, arguments):
            return {"id": call_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)}}

        turns = [
            {"tool_calls": [call("c1", "read_file", {"path": "stats.py"})]},
            {"tool_calls": [call("c2", "edit_file", {
                "path": "stats.py", "old_string": "    return ordered[n // 2]",
                "new_string": ("    middle = n // 2\n"
                               "    if n % 2:\n"
                               "        return ordered[middle]\n"
                               "    return (ordered[middle - 1] + ordered[middle]) / 2")})]},
            {"tool_calls": [call("c3", "finish", {"summary": "fixed median"})]},
        ]

        class Scripted:
            def __init__(self):
                self.index = 0

            def __call__(self, messages, tools):
                turn = turns[self.index]
                self.index += 1
                return ({"role": "assistant", "content": "", "tool_calls": turn["tool_calls"]},
                        "tool_calls", {})

        with tempfile.TemporaryDirectory() as scratch:
            result = run_task(TASKS[0], Path(scratch), target=None, model=None, decode_seed=37,
                              episode_deadline=30, policy=Scripted())
        self.assertTrue(result["success"], json.dumps(result["hidden_output"]))
        self.assertEqual(result["tool_calls"], 3)


if __name__ == "__main__":
    unittest.main()
