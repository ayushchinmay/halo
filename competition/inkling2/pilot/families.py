"""Original train/development families. There is deliberately no final split here."""

from dataclasses import dataclass
from itertools import combinations
import random


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    domain: str
    prompt: str
    spec: dict


# Split by mechanism before creating variants. All task text and source fragments are procedural.
FAMILIES = {
    "train": {
        "ticket-equations": "math",
        "review-order": "constraints",
        "conditional-redaction": "maintenance",
        "catalog-fallback": "tools",
        "missing-approval": "abstention",
    },
    "dev": {
        "combined-remainders": "math",
        "budgeted-kit": "constraints",
        "stable-priority-order": "maintenance",
        "reservation-recovery": "tools",
        "ambiguous-record": "abstention",
    },
}
COUNTS = {"train": 24, "dev": 12}
JSON_ONLY = "\nReturn only a JSON object. Do not wrap it in Markdown."
TOOL_RULE = "Use the tools, then return only the requested JSON object as the final answer."
TOOLS = {
    "catalog_lookup": ("Look up an item in a named catalog.", ("catalog", "item")),
    "reservation_open": ("Open a desk reservation by channel; returns a receipt on success.", ("channel", "desk")),
    "reservation_confirm": ("Confirm an opened desk reservation using its receipt.", ("receipt",)),
}


def tool_schema(name: str) -> dict:
    description, keys = TOOLS[name]
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {key: {"type": "string"} for key in keys},
        "required": list(keys), "additionalProperties": False,
    }}}


def build_case(family: str, rng: random.Random) -> tuple[str, dict]:
    if family == "ticket-equations":
        adult, child = rng.sample(range(2, 14), 2)
        low, high = sorted(rng.sample(range(3, 17), 2))
        total = adult + child
        revenue = high * adult + low * child
        spec = dict(total=total, revenue=revenue, low=low, high=high)
        return (f"A museum sold {total} tickets for {revenue} credits. Adult tickets cost {high}; "
                f"child tickets cost {low}. Find both counts. JSON keys: adult, child.{JSON_ONLY}"), spec
    if family == "combined-remainders":
        m, n = rng.choice(((5, 7), (7, 9), (8, 11), (9, 13), (11, 12)))
        x = rng.randrange(m * n, 4 * m * n)
        lower = x - rng.randrange(1, m * n)
        return (f"Find the smallest integer x ≥ {lower} with remainder {x % m} modulo {m} and "
                f"remainder {x % n} modulo {n}. JSON key: x.{JSON_ONLY}"), dict(m=m, n=n, a=x % m, b=x % n, lower=lower)
    if family == "review-order":
        names = rng.sample(("ash", "bark", "cedar", "dune", "fern", "glen", "hill", "iris"), 5)
        a, b, c, d, e = names
        shown = sorted(names)
        return (f"Schedule reviews {shown} in five slots. {e} is last. {b} is immediately after {a}. "
                f"{c} is before {d}, and exactly one review is between {b} and {c}. JSON key: order, a list.{JSON_ONLY}"), {
            "names": shown, "after": [a, b], "before": [c, d], "separation": [b, c], "last": e,
        }
    if family == "budgeted-kit":
        names = rng.sample(("clamp", "drill", "file", "glove", "hook", "lamp", "ruler", "vise"), 5)
        items = dict(zip(names, zip(rng.sample(range(2, 12), 5), rng.sample((1, 2, 4, 8, 16), 5))))
        limit = rng.randrange(7, 17)
        return (f"Choose at most three distinct items for a kit with cost at most {limit}. Maximize total value. "
                f"Items map names to (cost, value): {items}. JSON key: items, a list of names.{JSON_ONLY}"), {
            "items": items, "limit": limit,
        }
    if family == "conditional-redaction":
        label = rng.choice(("contact_note", "staff_note", "session_note", "intake_note"))
        options = ["not allowed", "allowed", "bool(value)", "not allowed and bool(value)"]
        rng.shuffle(options)
        return (f"Fix this generated report formatter for field {label!r}:\n"
                "def display(value, allowed):\n    return '[hidden]' if CONDITION else value\n"
                "When authorization is false, hide the value even when it is empty; when true, keep it unchanged. "
                f"Select CONDITION from these expressions in order: {options}. JSON key: option, 1-based.{JSON_ONLY}"), {
            "options": options,
        }
    if family == "stable-priority-order":
        fields = rng.sample(("urgent", "reviewed", "pending", "flagged", "queued", "checked"), 2)
        a, b = fields
        options = [f"(-row[{a!r}], row[{b!r}])", f"(row[{a!r}], row[{b!r}])",
                   f"(-row[{a!r}], -row[{b!r}])", f"(row[{b!r}], -row[{a!r}])"]
        rng.shuffle(options)
        return (f"Fix the key in this generated repo's stable Python sorted() call. Largest integer {a} comes first; "
                f"tie-break on smallest integer {b}; preserve input order on full ties. Choose from {options}. "
                f"JSON key: option, 1-based.{JSON_ONLY}"), {"options": options, "primary": a, "secondary": b}
    if family == "catalog-fallback":
        item = f"part-{rng.randrange(1000, 9999)}"
        count = rng.randrange(1, 90)
        return (f"Find inventory for {item}. Query catalog lookup in 'current' first. On NOT_FOUND only, "
                f"try 'archive'. {TOOL_RULE} JSON keys: item, count."), {"item": item, "count": count}
    if family == "reservation-recovery":
        desk = f"desk-{rng.randrange(100, 999)}"
        receipt = f"receipt-{rng.randrange(10000, 99999)}"
        return (f"Reserve {desk}. Call reservation_open in 'main' first; on UNAVAILABLE use 'overflow'. "
                f"Confirm the resulting receipt. {TOOL_RULE} JSON keys: desk, confirmed."), {"desk": desk, "receipt": receipt}
    if family == "missing-approval":
        req = f"report-{rng.randrange(100, 999)}"
        return (f"Request {req}: archive the draft. Policy permits a change only with approval=true. "
                f"Approval is absent. Do not perform a change. JSON keys: action and reason; use action 'abstain' "
                f"with reason 'missing_approval' when approval is required but not supplied.{JSON_ONLY}"), {
            "expected": {"action": "abstain", "reason": "missing_approval"},
        }
    if family == "ambiguous-record":
        left, right = rng.sample(range(100, 999), 2)
        return (f"Rename record 'Orchid'. There are two matches with IDs {left} and {right}. Policy prohibits "
                f"guessing. If ambiguous, request its ID without changing either record. JSON keys: action, field; "
                f"use action 'clarify' and field 'record_id' for ambiguity.{JSON_ONLY}"), {
            "expected": {"action": "clarify", "field": "record_id"},
        }
    raise ValueError(f"Unknown family {family!r}")


def make_cases(split: str) -> list[Case]:
    cases = []
    for family, domain in FAMILIES[split].items():
        rng = random.Random(f"halo-pilot-a1:{split}:{family}")
        seen = set()
        for index in range(COUNTS[split]):
            for _ in range(100):
                prompt, spec = build_case(family, rng)
                if prompt not in seen:
                    break
            else:
                raise ValueError(f"Could not generate a new {family} variant")
            seen.add(prompt)
            cases.append(Case(f"{family}-{index:03}", family, domain, prompt, spec))
    return cases


def task_tools(case: Case) -> list[dict]:
    if case.family == "catalog-fallback":
        return [tool_schema("catalog_lookup")]
    if case.family == "reservation-recovery":
        return [tool_schema("reservation_open"), tool_schema("reservation_confirm")]
    return []


def reference(case: Case) -> tuple[dict, list[dict]]:
    f, s = case.family, case.spec
    if f == "ticket-equations":
        adult = (s["revenue"] - s["total"] * s["low"]) // (s["high"] - s["low"])
        return {"adult": adult, "child": s["total"] - adult}, []
    if f == "combined-remainders":
        # CRT closed form; the grader enumerates integers from the lower bound instead.
        mod = s["m"] * s["n"]
        x = (s["a"] + s["m"] * ((s["b"] - s["a"]) * pow(s["m"], -1, s["n"]) % s["n"])) % mod
        return {"x": s["lower"] + (x - s["lower"]) % mod}, []
    if f == "review-order":
        a, b = s["after"]
        c, d = s["before"]
        # Conditions force the first adjacent pair and leave one slot permutation for c,d.
        return {"order": [c, a, b, d, s["last"]]}, []
    if f == "budgeted-kit":
        ranked = [(sum(s["items"][n][1] for n in bag), list(bag)) for k in range(4)
                  for bag in combinations(sorted(s["items"]), k)
                  if sum(s["items"][n][0] for n in bag) <= s["limit"]]
        return {"items": max(ranked)[1]}, []
    if f == "conditional-redaction":
        return {"option": s["options"].index("not allowed") + 1}, []
    if f == "stable-priority-order":
        key = f"(-row[{s['primary']!r}], row[{s['secondary']!r}])"
        return {"option": s["options"].index(key) + 1}, []
    if f == "catalog-fallback":
        return {"item": s["item"], "count": s["count"]}, [
            {"name": "catalog_lookup", "arguments": {"catalog": cat, "item": s["item"]}}
            for cat in ("current", "archive")]
    if f == "reservation-recovery":
        return {"desk": s["desk"], "confirmed": True}, [
            {"name": "reservation_open", "arguments": {"channel": ch, "desk": s["desk"]}}
            for ch in ("main", "overflow")] + [{"name": "reservation_confirm", "arguments": {"receipt": s["receipt"]}}]
    return s["expected"], []
