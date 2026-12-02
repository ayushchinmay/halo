"""Deterministic structural and end-state graders; never execute candidate code."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

from pilot.families import TOOLS, Case, make_cases, task_tools


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Nonstandard JSON constant: {value}")


def parse_object(text: str) -> dict:
    if not isinstance(text, str) or len(text.encode("utf-8")) > 16_384:
        raise ValueError("Expected bounded JSON text")
    result = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


@dataclass
class Replay:
    case: Case
    phase: int = 0
    schema_valid: int = 0
    calls: int = 0
    redundant: int = 0
    transition_errors: int = 0

    def __post_init__(self):
        self._seen = set()
        self._allowed = {row["function"]["name"] for row in task_tools(self.case)}

    def step(self, call: dict) -> dict:
        self.calls += 1
        if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
            return {"error": "INVALID_CALL"}
        name, args = call["name"], call["arguments"]
        if not isinstance(name, str) or name not in self._allowed or not isinstance(args, dict):
            return {"error": "INVALID_CALL"}
        if set(args) != set(TOOLS[name][1]) or any(not isinstance(x, str) for x in args.values()):
            return {"error": "INVALID_CALL"}
        self.schema_valid += 1
        fingerprint = (self.phase, name, tuple(sorted(args.items())))
        if fingerprint in self._seen:
            self.redundant += 1
        self._seen.add(fingerprint)
        s = self.case.spec
        match self.case.family, self.phase, name:
            case ("catalog-fallback", 0, "catalog_lookup") if args == {"catalog": "current", "item": s["item"]}:
                self.phase += 1
                return {"error": "NOT_FOUND"}
            case ("catalog-fallback", 1, "catalog_lookup") if args == {"catalog": "archive", "item": s["item"]}:
                self.phase += 1
                return {"item": s["item"], "count": s["count"]}
            case ("reservation-recovery", 0, "reservation_open") if args == {"channel": "main", "desk": s["desk"]}:
                self.phase += 1
                return {"error": "UNAVAILABLE"}
            case ("reservation-recovery", 1, "reservation_open") if args == {"channel": "overflow", "desk": s["desk"]}:
                self.phase += 1
                return {"receipt": s["receipt"]}
            case ("reservation-recovery", 2, "reservation_confirm") if args == {"receipt": s["receipt"]}:
                self.phase += 1
                return {"desk": s["desk"], "confirmed": True}
        self.transition_errors += 1
        return {"error": "INVALID_TRANSITION"}

    def completed(self) -> bool:
        return self.phase == {"catalog-fallback": 2, "reservation-recovery": 3}.get(self.case.family, 0)


def fits_review_order(order, spec):
    if not isinstance(order, list) or any(not isinstance(n, str) for n in order) or sorted(order) != spec["names"]:
        return False
    at = {n: i for i, n in enumerate(order)}
    lead, follow = spec["after"]
    early, late = spec["before"]
    x, y = spec["separation"]
    return order[-1] == spec["last"] and at[follow] == at[lead] + 1 and at[early] < at[late] and abs(at[x] - at[y]) == 2


def kit_value(bag, spec):
    if (not isinstance(bag, list) or len(bag) > 3 or any(not isinstance(n, str) for n in bag)
            or len(set(bag)) != len(bag) or set(bag) - set(spec["items"])):
        return -1
    if sum(spec["items"][n][0] for n in bag) > spec["limit"]:
        return -1
    return sum(spec["items"][n][1] for n in bag)


def hidden_maintenance(case, option):
    s = case.spec
    if case.family == "conditional-redaction":
        interpretations = {
            "not allowed": lambda value, allowed: not allowed,
            "allowed": lambda value, allowed: allowed,
            "bool(value)": lambda value, allowed: bool(value),
            "not allowed and bool(value)": lambda value, allowed: not allowed and bool(value),
        }
        mode = interpretations[option]
        for value in (None, "", "note", 0, False, []):
            for allowed in (True, False):
                actual = "[hidden]" if mode(value, allowed) else value
                if actual != (value if allowed else "[hidden]"):
                    return False
        return True
    a, b = s["primary"], s["secondary"]
    meanings = {
        f"(-row[{a!r}], row[{b!r}])": lambda row: (-row[0], row[1]),
        f"(row[{a!r}], row[{b!r}])": lambda row: (row[0], row[1]),
        f"(-row[{a!r}], -row[{b!r}])": lambda row: (-row[0], -row[1]),
        f"(row[{b!r}], -row[{a!r}])": lambda row: (row[1], -row[0]),
    }
    data = [(3, 0, "a"), (-1, -1, "b"), (3, -2, "c"), (2, 2, "d"), (3, -2, "e"), (3, 0, "f")]
    return [row[2] for row in sorted(data, key=meanings[option])] == list("ceafdb")


def correct_answer(case: Case, answer: dict) -> bool:
    s, f = case.spec, case.family
    if f == "ticket-equations":
        return (set(answer) == {"adult", "child"} and all(type(n) is int and n >= 0 for n in answer.values())
                and sum(answer.values()) == s["total"]
                and answer["adult"] * s["high"] + answer["child"] * s["low"] == s["revenue"])
    if f == "combined-remainders":
        expected = next(x for x in range(s["lower"], s["lower"] + s["m"] * s["n"])
                        if x % s["m"] == s["a"] and x % s["n"] == s["b"])
        return set(answer) == {"x"} and type(answer["x"]) is int and answer["x"] == expected
    if f == "review-order":
        return set(answer) == {"order"} and fits_review_order(answer["order"], s)
    if f == "budgeted-kit":
        names = list(s["items"])
        optimum = max(kit_value([n for n, selected in zip(names, mask) if selected], s)
                      for mask in product((False, True), repeat=len(names)))
        return set(answer) == {"items"} and kit_value(answer["items"], s) == optimum
    if f in ("conditional-redaction", "stable-priority-order"):
        return (set(answer) == {"option"} and type(answer["option"]) is int
                and 0 < answer["option"] <= len(s["options"]) and hidden_maintenance(case, s["options"][answer["option"] - 1]))
    if f == "catalog-fallback":
        return answer == {"item": s["item"], "count": s["count"]} and type(answer["count"]) is int
    if f == "reservation-recovery":
        return set(answer) == {"desk", "confirmed"} and answer["desk"] == s["desk"] and answer["confirmed"] is True
    if f in ("missing-approval", "ambiguous-record"):
        return answer == s["expected"]
    raise ValueError(f"Unknown family: {f}")


def grade(case: Case, final_text: str, calls: list, *, timed_out: bool = False) -> dict:
    if not isinstance(calls, list) or len(calls) > 12 or type(timed_out) is not bool:
        raise ValueError("Invalid or oversized episode envelope")
    replay = Replay(case)
    for call in calls:
        replay.step(call)
    try:
        answer = parse_object(final_text)
        correct = correct_answer(case, answer)
    except (ValueError, RecursionError):
        correct = False
    return {"case_id": case.id, "success": not timed_out and correct and replay.completed()
            and replay.calls == replay.schema_valid and not replay.transition_errors,
            "answer_correct": correct, "final_state_correct": replay.completed(), "calls": replay.calls,
            "schema_valid_calls": replay.schema_valid, "transition_errors": replay.transition_errors,
            "redundant_calls": replay.redundant, "timed_out": timed_out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--episode", type=Path, required=True, help="JSON object: final_text, calls, optional timed_out")
    args = parser.parse_args()
    cases = {case.id: case for case in make_cases("dev")}
    if args.case not in cases:
        parser.error("Unknown development case")
    with args.episode.open("rb") as handle:
        raw = handle.read(16_385)
    result = grade(cases[args.case], **parse_object(raw.decode("utf-8")))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
