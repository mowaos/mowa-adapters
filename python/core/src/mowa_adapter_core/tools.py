"""The five tools (section 4), and the checks made before anything is sent."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from .payload import PayloadError, parse_payload
from .results import WRITE_TOOLS, Refused


@dataclass(frozen=True)
class Tool:
    """A tool as every framework shows it to the model."""

    name: str
    description: str
    input_schema: dict[str, Any]

    @property
    def writes(self) -> bool:
        return self.name in WRITE_TOOLS


def _load() -> dict[str, Tool]:
    data = json.loads(files(__package__).joinpath("tools.json").read_text(encoding="utf-8"))
    return {t["name"]: Tool(t["name"], t["description"], t["inputSchema"]) for t in data["tools"]}


TOOLS: Mapping[str, Tool] = _load()


def prepare_arguments(tool: str, arguments: Mapping[str, Any]) -> dict[str, Any] | Refused:
    """Check the model's arguments and return those to send to the host, or the refusal (AC-11, AC-15)."""
    if tool not in TOOLS:
        return _invalid(f"there is no tool '{tool[:64]}'")
    schema = TOOLS[tool].input_schema
    properties = schema["properties"]
    for name in arguments:
        if name not in properties:
            return _invalid(f"{tool} has no field '{str(name)[:64]}'")
    for name in schema["required"]:
        if name not in arguments:
            return _invalid(f"{tool} needs the field '{name}'")
    for name, value in arguments.items():
        problem = _problem(value, properties[name])
        if problem:
            return _invalid(f"'{name}' {problem}")
    ready = dict(arguments)
    if "payloadJson" in ready:
        try:
            ready["payload"] = parse_payload(ready.pop("payloadJson"))
        except PayloadError as err:
            return Refused(
                "INVALID_PAYLOAD",
                f"{err} Nothing was sent. Correct payloadJson and call the tool again.",
                "ADAPTER",
            )
    return ready


def _problem(value: object, rule: Mapping[str, Any]) -> str | None:
    if rule["type"] == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            return "must be a whole number"
        if not rule["minimum"] <= value <= rule["maximum"]:
            return f"must be from {rule['minimum']} to {rule['maximum']}"
        return None
    if not isinstance(value, str):
        return "must be a string"
    # fullmatch: '$' alone would also accept a final line break.
    if "pattern" in rule and not re.fullmatch(rule["pattern"].removesuffix("$"), value):
        return f"must match {rule['pattern']}"
    return None


def _invalid(why: str) -> Refused:
    return Refused(
        "INVALID_ARGUMENT",
        f"Invalid call: {why}. Nothing was sent. Correct the call and send it again.",
        "ADAPTER",
    )
