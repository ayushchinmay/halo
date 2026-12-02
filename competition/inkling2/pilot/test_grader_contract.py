"""Grader contract: known-correct episodes must pass, known-bad ones must fail, for every dev family.

The point is to establish that the panel can distinguish a good answer from a bad one *before* any
model output is scored. Two kinds of evidence are used, and they are not the same strength:

* The math and tool families are checked against ``families.reference``, which computes answers by a
  different route than ``grade.correct_answer`` verifies them (closed-form CRT and algebra versus
  bounded enumeration and constraint checks), so agreement is a genuine cross-check.
* The two option-selection families cannot be cross-checked that way: ``reference`` looks up the
  literal expression. For those the grader is instead required to be *decisive* — exactly one of the
  four offered options passes its hidden tests — which catches an ambiguous or universally-accepted
  option set without assuming the reference is right.

A grader that passes every mutation is not a stricter test; it is no test at all.
"""

import json
import unittest

from pilot.families import make_cases, reference
from pilot.grade import grade, hidden_maintenance

CASES = make_cases("dev")
TOOL_FAMILIES = ("catalog-fallback", "reservation-recovery")
OPTION_FAMILIES = ("conditional-redaction", "stable-priority-order")


class PanelShapeTests(unittest.TestCase):
    def test_the_development_panel_is_sixty_distinct_cases_across_five_domains(self):
        self.assertEqual(len(CASES), 60)
        self.assertEqual(len({case.id for case in CASES}), 60)
        self.assertEqual(sorted({case.domain for case in CASES}),
                         ["abstention", "constraints", "maintenance", "math", "tools"])
        self.assertEqual(len({case.family for case in CASES}), 5)


class AcceptanceTests(unittest.TestCase):
    def test_every_reference_episode_grades_as_success(self):
        for case in CASES:
            answer, calls = reference(case)
            with self.subTest(case=case.id):
                result = grade(case, json.dumps(answer), calls)
                self.assertTrue(result["success"], result)
                self.assertTrue(result["answer_correct"])
                self.assertTrue(result["final_state_correct"])
                self.assertEqual(result["schema_valid_calls"], len(calls))


class RefutationTests(unittest.TestCase):
    """Each mutation must be rejected, and rejected for the stated reason."""

    def test_a_wrong_answer_fails_without_disturbing_final_state(self):
        for case in CASES:
            answer, calls = reference(case)
            broken = dict(answer)
            first_key = sorted(broken)[0]
            broken[first_key] = "definitely-not-the-answer"
            with self.subTest(case=case.id):
                result = grade(case, json.dumps(broken), calls)
                self.assertFalse(result["answer_correct"])
                self.assertFalse(result["success"])

    def test_tool_families_fail_when_the_calls_are_omitted_even_if_the_answer_is_right(self):
        checked = 0
        for case in CASES:
            if case.family not in TOOL_FAMILIES:
                continue
            checked += 1
            answer, _ = reference(case)
            result = grade(case, json.dumps(answer), [])
            self.assertTrue(result["answer_correct"])   # the text alone is right
            self.assertFalse(result["final_state_correct"])
            self.assertFalse(result["success"], result)
        self.assertEqual(checked, 12)  # 12 cases per family in the dev split

    def test_a_schema_invalid_call_fails_even_when_the_rest_is_correct(self):
        for case in CASES:
            if case.family not in TOOL_FAMILIES:
                continue
            answer, calls = reference(case)
            broken = calls + [{"name": calls[0]["name"], "arguments": {}}]  # missing required keys
            with self.subTest(case=case.id):
                result = grade(case, json.dumps(answer), broken)
                self.assertLess(result["schema_valid_calls"], result["calls"])
                self.assertFalse(result["success"])

    def test_redundancy_counts_only_repeated_calls_that_did_not_advance_the_state(self):
        """The redundancy metric is narrow, and the panel must not be read as if it were broad.

        A fingerprint is (phase, name, arguments), and a *successful* call advances the phase, so a
        re-issued successful call can never match its own earlier fingerprint: it becomes a transition
        error instead. Only a repeated call that failed to advance the state (a no-op or an error
        response) increments `redundant_calls`. So the metric flags stuck agents, not wasteful ones.
        """
        case = next(c for c in CASES if c.family == "reservation-recovery")
        answer, calls = reference(case)
        # At phase 2 only reservation_confirm advances, so two identical reservation_open calls repeat
        # inside one phase: the second is redundant and both are transition errors.
        repeated = [calls[0], calls[1], calls[1], calls[1], calls[2]]
        result = grade(case, json.dumps(answer), repeated)
        self.assertEqual(result["redundant_calls"], 1)
        self.assertEqual(result["transition_errors"], 2)
        self.assertFalse(result["success"])

    def test_a_repeated_successful_call_is_not_counted_as_redundant(self):
        case = next(c for c in CASES if c.family == "reservation-recovery")
        answer, calls = reference(case)
        result = grade(case, json.dumps(answer), [calls[0], calls[1], calls[2], calls[1]])
        self.assertEqual(result["redundant_calls"], 0)
        self.assertGreater(result["transition_errors"], 0)

    def test_malformed_or_non_object_answers_fail(self):
        case = CASES[0]
        answer, calls = reference(case)
        for text in ("not json at all", "[1, 2, 3]", '{"a": 1, "a": 2}', ""):
            with self.subTest(text=text[:20]):
                self.assertFalse(grade(case, text, calls)["answer_correct"])

    def test_a_timeout_fails_even_with_a_perfect_episode(self):
        case = CASES[0]
        answer, calls = reference(case)
        result = grade(case, json.dumps(answer), calls, timed_out=True)
        self.assertTrue(result["answer_correct"])
        self.assertFalse(result["success"])
        self.assertTrue(result["timed_out"])

    def test_an_oversized_episode_is_refused_rather_than_graded(self):
        case = next(c for c in CASES if c.family == "reservation-recovery")
        answer, calls = reference(case)
        with self.assertRaisesRegex(ValueError, "oversized episode envelope"):
            grade(case, json.dumps(answer), calls * 5)  # 15 calls, envelope caps at 12


class OptionDecisivenessTests(unittest.TestCase):
    def test_exactly_one_offered_option_passes_each_option_family(self):
        checked = 0
        for case in CASES:
            if case.family not in OPTION_FAMILIES:
                continue
            checked += 1
            passing = [index for index, option in enumerate(case.spec["options"], start=1)
                       if hidden_maintenance(case, option)]
            with self.subTest(case=case.id):
                self.assertEqual(len(passing), 1, f"{case.family} options: {case.spec['options']}")
                self.assertEqual(passing[0], reference(case)[0]["option"])
        self.assertEqual(checked, 12)

    def test_the_wrong_option_is_rejected_by_the_grader(self):
        for case in CASES:
            if case.family not in OPTION_FAMILIES:
                continue
            correct = reference(case)[0]["option"]
            wrong = next(i for i in range(1, 5) if i != correct)
            with self.subTest(case=case.id):
                self.assertFalse(grade(case, json.dumps({"option": wrong}), [])["success"])
                self.assertTrue(grade(case, json.dumps({"option": correct}), [])["success"])


if __name__ == "__main__":
    unittest.main()
