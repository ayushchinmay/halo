"""Render verified tool/agentic scenarios under Hermes, Pi and OpenCode schemas.

The state machine is executed once; error-producing calls are dropped for positive SFT
records, so every positive has zero tool errors. The same plan is then re-rendered with
three different tool-name and argument-name conventions, which is the multi-harness
generalization target.
"""

from copy import deepcopy
import json

from posttrain import agentic, tooluse
from posttrain.common import Record, assistant_tool_turn, call, compact, tool_turn

HARNESSES = ("hermes", "pi", "opencode")

HARNESS_PROMPT = {
    "hermes": "Tools follow the Hermes/OpenAI function schema. Use the exact tool name and argument names.",
    "pi": "Tools follow the Pi schema. Names are dotted and argument names are Pi-style; use them exactly.",
    "opencode": "Tools follow the OpenCode schema. Names are camelCase and argument names are OpenCode-style; use them exactly.",
}

ARG_ALIASES = {
    "warehouse": {"pi": "location", "opencode": "site"},
    "sku": {"pi": "item_code", "opencode": "item"},
    "qty": {"pi": "quantity", "opencode": "count"},
    "from_warehouse": {"pi": "source", "opencode": "from_site"},
    "to_warehouse": {"pi": "target", "opencode": "to_site"},
    "date": {"pi": "day", "opencode": "on"},
    "duration_min": {"pi": "duration", "opencode": "minutes"},
    "slot_id": {"pi": "slot", "opencode": "slot_ref"},
    "attendee": {"pi": "person", "opencode": "attendee_name"},
    "ticket_id": {"pi": "ticket", "opencode": "ticket_ref"},
    "title": {"pi": "subject", "opencode": "summary"},
    "comment": {"pi": "note", "opencode": "body"},
    "service": {"pi": "app", "opencode": "service_name"},
    "bin_id": {"pi": "bin", "opencode": "bin_ref"},
    "zone": {"pi": "area", "opencode": "zone_name"},
    "delta": {"pi": "change", "opencode": "adjustment"},
    "env": {"pi": "environment", "opencode": "env_name"},
    "version": {"pi": "release", "opencode": "version_tag"},
    "metric": {"pi": "measure", "opencode": "metric_name"},
    "window": {"pi": "period", "opencode": "window_min"},
    "team": {"pi": "group", "opencode": "team_name"},
    "alert_id": {"pi": "alert", "opencode": "alert_ref"},
}


def _name(canonical: str, harness: str) -> str:
    if harness == "hermes":
        return canonical
    if harness == "pi":
        return canonical.replace("_", ".")
    head, *tail = canonical.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in tail)


def _arg(canonical: str, harness: str) -> str:
    if harness == "hermes":
        return canonical
    return ARG_ALIASES.get(canonical, {}).get(harness, canonical)


def _schema(tool: dict, harness: str) -> dict:
    out = deepcopy(tool)
    function = out["function"]
    function["name"] = _name(function["name"], harness)
    params = function["parameters"]
    params["properties"] = {_arg(key, harness): value for key, value in params["properties"].items()}
    params["required"] = [_arg(key, harness) for key in params.get("required", [])]
    return out


def _reason(name: str) -> str:
    if any(word in name for word in ("get", "list", "count", "stock", "find", "health", "read")):
        return "Inspect the current state before changing it."
    if any(word in name for word in ("book", "transfer", "adjust", "deploy", "test", "build", "migrate")):
        return "Apply the next valid action from the observed state."
    if any(word in name for word in ("verify", "ack", "escalate", "close")):
        return "Finish the state change and confirm the requested result."
    return "Use the listed tool with the schema's exact argument names."


def clean_execute(scenario) -> Record | None:
    """Replay the plan without error-producing calls; return None if the oracle no longer holds."""
    state = deepcopy(scenario.initial)
    messages = [{"role": "user", "content": scenario.prompt}]
    for index, (name, arguments) in enumerate(scenario.plan, 1):
        observation = scenario.handlers[name](state, arguments)
        if isinstance(observation, dict) and "error" in observation:
            continue
        call_id = f"call-{index:02d}"
        turn = assistant_tool_turn([call(call_id, name, arguments)], "")
        turn["reasoning_content"] = _reason(name)
        messages.append(turn)
        messages.append(tool_turn(call_id, observation, name))
    messages.append({"role": "assistant", "content": compact(scenario.final),
                     "reasoning_content": "The requested state is reached; return the verified JSON result."})
    if not scenario.verify(state, scenario.final):
        return None
    track = "agentic" if scenario.id.startswith("agent-") else "tooluse"
    return Record(scenario.id, track, scenario.domain, messages, scenario.tools,
                  tags=(f"variant-{scenario.variant}",))


def transform(record: Record, harness: str) -> Record:
    messages = [{"role": "system", "content": HARNESS_PROMPT[harness]}]
    for message in record.messages:
        item = deepcopy(message)
        if item.get("role") == "assistant" and item.get("tool_calls"):
            item.setdefault("reasoning_content", _reason(item["tool_calls"][0]["function"]["name"]))
            for tool_call in item["tool_calls"]:
                function = tool_call["function"]
                canonical = function["name"]
                function["name"] = _name(canonical, harness)
                function["arguments"] = {_arg(key, harness): value
                                         for key, value in function["arguments"].items()}
        elif item.get("role") == "tool" and item.get("name"):
            item["name"] = _name(item["name"], harness)
        messages.append(item)
    return Record(f"{record.id}-{harness}", record.track, record.domain, messages,
                  [_schema(tool, harness) for tool in record.tools],
                  tags=record.tags + (f"harness-{harness}",))


def positives() -> list[Record]:
    records = []
    clean = []
    for scenario in tooluse.cases() + agentic.cases():
        record = clean_execute(scenario)
        if record is None:
            continue
        clean.append(record)
        records.extend(transform(record, harness) for harness in HARNESSES)
    return records


def clean_count() -> int:
    return sum(clean_execute(scenario) is not None
               for scenario in tooluse.cases() + agentic.cases())
