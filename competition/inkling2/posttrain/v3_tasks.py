"""v3 data builders: fresh teacher repos, perturbed harnesses, replay, raw completions."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

from pilot.families import make_cases
from pilot.prepare import example as pilot_example
from posttrain import v2_coding, v2_harness
from posttrain.common import Record
from posttrain import tooluse, agentic
from eval.instruction_suite import CASES as INSTRUCTION_CASES

ROOT = Path(__file__).resolve().parent.parent

V3_DOMAINS = (
    ("forecast", "Forecast", "units", "lift", "floor"),
    ("claims", "Claim", "cents", "factor", "limit"),
    ("fleet", "Vehicle", "miles", "rate", "cutoff"),
    ("sensors", "Reading", "value", "scale", "threshold"),
    ("contracts", "Clause", "days", "penalty", "cap"),
    ("permits", "Permit", "weeks", "fee", "ceiling"),
    ("refunds", "Refund", "cents", "ratio", "minimum"),
    ("telemetry", "Probe", "samples", "weight", "quota"),
    ("quotas", "Quota", "units", "multiplier", "floor"),
    ("freight", "Shipment", "kilos", "surcharge", "limit"),
)

# Eight schema styles: the three requested harnesses plus five renamed variants.
STYLE_NAMES = ("hermes", "pi", "opencode", "alt_a", "alt_b", "alt_c", "alt_d", "alt_e")


def teacher_cases(per_domain: int = 80) -> list[v2_coding.RepoCase]:
    saved = v2_coding.DOMAINS
    try:
        v2_coding.DOMAINS = V3_DOMAINS
        cases = []
        for idx in range(len(V3_DOMAINS)):
            for variant in range(per_domain):
                cases.append(v2_coding.multi_case(idx, variant))
        return cases
    finally:
        v2_coding.DOMAINS = saved


def _eval_texts() -> list[str]:
    texts = [task.prompt for task in __import__("coding_eval.tasks", fromlist=["TASKS"]).TASKS]
    for case in v2_coding.cases():
        if int(case.id.rsplit("-", 1)[-1]) % 6 == 0:
            texts.append(case.prompt)
    for scenario in tooluse.cases() + agentic.cases():
        if scenario.variant == 3:
            texts.append(scenario.prompt)
    texts += [prompt for _, prompt, _ in INSTRUCTION_CASES]
    hep = Path("/tmp/hep.jsonl")
    if hep.is_file():
        for line in hep.read_text().splitlines():
            if line:
                texts.append(json.loads(line)["prompt"])
    return texts


def _norm(text: str) -> list[str]:
    import re
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).split()


def _shingles(words: list[str], n: int = 5) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


EVAL_SHINGLES = [_shingles(_norm(text)) for text in _eval_texts()]


def near_eval(text: str, threshold: float = 0.82) -> bool:
    words = _norm(text)
    shingles = _shingles(words)
    if not shingles:
        return False
    for other in EVAL_SHINGLES:
        overlap = len(shingles & other)
        if overlap / len(shingles | other) > threshold:
            return True
    return False


def perturb(record: Record, style: str) -> Record:
    if style in v2_harness.HARNESSES:
        return v2_harness.transform(record, style)
    base = v2_harness.transform(record, "hermes")
    suffix = {"alt_a": "_v3", "alt_b": "_alt", "alt_c": "_x", "alt_d": "_q", "alt_e": "_r"}[style]
    messages = []
    for message in base.messages:
        item = json.loads(json.dumps(message))
        if item.get("role") == "assistant" and item.get("tool_calls"):
            for tool_call in item["tool_calls"]:
                function = tool_call["function"]
                function["name"] = function["name"] + suffix
                function["arguments"] = {key + suffix: value for key, value in function["arguments"].items()}
        elif item.get("role") == "tool" and item.get("name"):
            item["name"] = item["name"] + suffix
        messages.append(item)
    tools = []
    for tool in base.tools:
        item = json.loads(json.dumps(tool))
        item["function"]["name"] += suffix
        item["function"]["parameters"]["properties"] = {
            key + suffix: value for key, value in item["function"]["parameters"]["properties"].items()}
        item["function"]["parameters"]["required"] = [
            key + suffix for key in item["function"]["parameters"].get("required", [])]
        tools.append(item)
    return Record(base.id + "-" + style, base.track, base.domain, messages, tools,
                  tags=base.tags + (f"style-{style}",))


def tool_records(limit: int = 325) -> list[Record]:
    records = []
    for scenario in tooluse.cases() + agentic.cases():
        if scenario.variant not in (0, 1, 2):
            continue
        clean = v2_harness.clean_execute(scenario)
        if clean is None:
            continue
        original = tooluse.execute(scenario)
        for style_index, style in enumerate(STYLE_NAMES):
            source = original if style_index == 3 else clean
            rendered = perturb(source, style)
            if style_index == 3:
                rendered.tags = rendered.tags + ("error-recovery",)
            records.append(rendered)
    records.sort(key=lambda record: hashlib.sha256(record.id.encode()).hexdigest())
    return records[:limit]


def v2_replay(limit: int = 185) -> list[Record]:
    rows = [json.loads(line) for line in (ROOT / "data-v2" / "train.jsonl").read_text().splitlines() if line]
    rows.sort(key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
    out = []
    for row in rows:
        out.append(Record(row["id"] + "-v3r", row["track"], row["domain"],
                          row["messages"], row.get("tools", []), tags=tuple(row.get("tags", [])) + ("v2-replay",)))
        if len(out) >= limit:
            break
    return out


def panel_records(limit: int = 120) -> list[Record]:
    out = []
    for case in make_cases("train")[:limit]:
        item = pilot_example(case)
        messages = item["messages"]
        for message in messages:
            if message.get("role") == "assistant":
                message["reasoning_content"] = "Apply the verified procedure and return the requested JSON."
        out.append(Record("v3-panel-" + case.id, "general", case.domain, messages,
                          item.get("tools", []), tags=("pilot-train", "budgeted-kit")))
    return out


CHAT_CASES = (
    ("Say exactly: ready", "ready"),
    ("Return JSON with keys ok and count; ok=true, count=2.", '{"ok":true,"count":2}'),
    ("Reply with exactly three bullet lines, each starting with '- '.", "- a\n- b\n- c"),
    ("Answer in lowercase with exactly: pipeline", "pipeline"),
    ("Use exactly two sentences.", "First sentence. Second sentence."),
    ("Return only the integer 42.", "42"),
    ("Start with 'Result:' and then the word pass.", "Result: pass"),
    ("Return exactly a,b,c with no spaces.", "a,b,c"),
    ("End with DONE.", "DONE"),
    ("Return an empty JSON object.", "{}"),
)


def chat_records(limit: int = 60) -> list[Record]:
    out = []
    for index in range(limit):
        prompt, answer = CHAT_CASES[index % len(CHAT_CASES)]
        out.append(Record(f"v3-chat-{index:03d}", "general", "ifeval",
                          [{"role": "user", "content": prompt},
                           {"role": "assistant", "content": answer,
                            "reasoning_content": "Follow the format exactly."}],
                          [], tags=("ifeval-style", "concise")))
    return out


RAW_SPECS = (
    ("add", "a: int, b: int", "return a + b", "return a + b"),
    ("clamp", "value: int, low: int, high: int", "return max(low, min(value, high))", "return max(low, min(value, high))"),
    ("is_even", "n: int", "return n % 2 == 0", "return n % 2 == 0"),
    ("sign", "n: int", "return (n > 0) - (n < 0)", "return (n > 0) - (n < 0)"),
    ("square", "n: int", "return n * n", "return n * n"),
    ("cube", "n: int", "return n * n * n", "return n * n * n"),
    ("average", "values: list[float]", "return sum(values) / len(values) if values else 0.0", "return sum(values) / len(values) if values else 0.0"),
    ("minimum", "values: list[int]", "return min(values)", "return min(values)"),
    ("maximum", "values: list[int]", "return max(values)", "return max(values)"),
    ("abs_diff", "a: int, b: int", "return abs(a - b)", "return abs(a - b)"),
    ("gcd", "a: int, b: int", "while b:\n        a, b = b, a % b\n    return abs(a)", "while b:\n        a, b = b, a % b\n    return abs(a)"),
    ("factorial", "n: int", "result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result", "result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result"),
)


def raw_records(limit: int = 120) -> list[Record]:
    out = []
    for index in range(limit):
        name, args, body, _ = RAW_SPECS[index % len(RAW_SPECS)]
        suffix = index // len(RAW_SPECS)
        func = f"{name}_{suffix}" if suffix else name
        signature = f"def {func}({args}):"
        code = signature + "\n    " + body + "\n"
        prompt = ("Complete this Python function. Return only the full function code, "
                  "stop immediately after the final return, and add no tests or prose.\n\n" + signature + "\n")
        out.append(Record(f"v3-raw-{index:03d}", "raw", "function-completion",
                          [{"role": "user", "content": prompt},
                           {"role": "assistant", "content": code,
                            "reasoning_content": "Implement the body and stop after the return."}],
                          [], tags=("raw-completion", "stop-after-return")))
    return out
