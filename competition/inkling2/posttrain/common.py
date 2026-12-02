"""Shared record and JSONL helpers for the post-training task generator."""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re


def tool_schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False},
    }}


def call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


def assistant_tool_turn(calls: list[dict], content: str = "") -> dict:
    message = {"role": "assistant", "content": content, "tool_calls": calls}
    return message


def tool_turn(call_id: str, observation: dict, name: str | None = None) -> dict:
    message = {"role": "tool", "tool_call_id": call_id,
               "content": json.dumps(observation, sort_keys=True, separators=(",", ":"))}
    if name is not None:
        message["name"] = name
    return message


@dataclass
class Record:
    id: str
    track: str
    domain: str
    messages: list[dict]
    tools: list[dict] = field(default_factory=list)
    tags: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {"id": self.id, "track": self.track, "domain": self.domain,
                "messages": self.messages, "tools": self.tools, "tags": list(self.tags)}


def compact(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def normalize(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", text.casefold())
    return " ".join(text.split())


def digest(records: list[Record]) -> str:
    payload = "\n".join(compact(record.as_dict()) for record in records)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, records: list[Record]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(compact(record.as_dict()) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
