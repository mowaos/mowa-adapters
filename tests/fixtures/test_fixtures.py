"""The fixtures are consistent with each other and with the real host's captured answers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).parents[2] / "fixtures"


def load(name: str) -> Any:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


HOST = load("host/0.15.2.json")
CALLS: dict[str, Any] = HOST["calls"]
SCHEMA = load("schemas/host-0.15.schema.json")
TOOLS = {t["name"]: t for t in load("tools.json")["tools"]}
SHAPES = {"mowa_list_cases": "cases", "mowa_list_actions": "view", "mowa_get_case": "history"}


def answer(label: str) -> Any:
    return CALLS[label]["result"]["structuredContent"]


def view_of(label: str) -> Any:
    body = answer(label)
    return body.get("case") or body.get("current") or body


def ids(cases: list[dict[str, Any]]) -> list[str]:
    return [c.get("name") or f"{c['source']}:{c['code']}" for c in cases]


@pytest.mark.parametrize("label", CALLS)
def test_captured_answer_has_the_specified_shape(label: str) -> None:
    call = CALLS[label]
    refused = call["result"]["isError"]
    shape = "refused" if refused else SHAPES.get(call["tool"], "committed")
    Draft202012Validator({"$ref": f"#/$defs/{shape}", "$defs": SCHEMA["$defs"]}).validate(answer(label))
    assert refused == label.startswith("refused.")
    if refused:
        assert answer(label)["code"] == label.removeprefix("refused.")


def test_tools_match_the_host_except_for_the_two_documented_differences() -> None:
    host = {t["name"]: t["inputSchema"] for t in HOST["tools"]}
    assert list(host) == list(TOOLS)
    for name, tool in TOOLS.items():
        ours = {"payload" if p == "payloadJson" else p for p in tool["inputSchema"]["properties"]}
        assert ours == set(host[name]["properties"]), name
        extra = {"expect"} if name == "mowa_propose" else set()
        assert set(tool["inputSchema"]["required"]) == set(host[name].get("required", [])) | extra
        assert tool["inputSchema"]["additionalProperties"] is False


ARGUMENTS = load("arguments.json")["cases"]


@pytest.mark.parametrize("case", ARGUMENTS, ids=ids(ARGUMENTS))
def test_argument_cases_agree_with_the_tool_schemas(case: dict[str, Any]) -> None:
    schema = TOOLS[case["tool"]]["inputSchema"]
    valid = Draft202012Validator(schema).is_valid(case["arguments"])
    # Python's '$' also matches before a final line break; JSON Schema's (ECMA-262) does not.
    if any(isinstance(v, str) and v.endswith("\n") for v in case["arguments"].values()):
        valid = False
    assert valid == case["valid"]


PAYLOADS = load("payloads.json")["cases"]


@pytest.mark.parametrize("case", PAYLOADS, ids=ids(PAYLOADS))
def test_payload_cases_are_what_they_claim(case: dict[str, Any]) -> None:
    def constant(token: str) -> None:
        raise ValueError(token)

    assert ("payload" in case) != ("reason" in case)
    if case.get("reason") == "NOT_JSON":
        with pytest.raises(ValueError):
            json.loads(case["text"], parse_constant=constant)
        return
    parsed = json.loads(case["text"], parse_constant=constant)
    assert isinstance(parsed, dict) == (case.get("reason") != "NOT_OBJECT")
    if "payload" in case:
        assert parsed == case["payload"]


def test_every_payload_reason_has_a_case() -> None:
    reasons = {c["reason"] for c in PAYLOADS if "reason" in c} | {load("payloads.json")["nesting"]["reason"]}
    assert reasons == {
        "NOT_JSON",
        "NOT_OBJECT",
        "DUPLICATE_KEY",
        "NUMBER_FORMAT",
        "INTEGER_RANGE",
        "NESTING",
        "SURROGATE",
    }


TURNS = load("turn.json")["cases"]


@pytest.mark.parametrize("case", TURNS, ids=ids(TURNS))
def test_turn_cases_follow_the_table(case: dict[str, Any]) -> None:
    view = view_of(case["view"]) if isinstance(case["view"], str) else case["view"]
    kinds = {e["kind"] for e in view["awaitingConfirmation"]}
    handoff = view["state"] in case["config"].get("handoffStates", []) or bool(
        kinds & set(case["config"].get("handoffEffects", []))
    )
    rows = [
        (view["terminal"], "ENDED"),
        (handoff, "WAITING"),
        (bool(view["actions"]), "READY"),
        (bool(view["waitingFor"] or kinds), "WAITING"),
        (True, "STUCK"),
    ]
    assert case["turn"] == next(turn for matches, turn in rows if matches)


REFUSALS = load("refusals.json")["cases"]


def test_every_captured_refusal_has_a_category() -> None:
    listed = {c["code"] for c in REFUSALS if c["source"] == "HOST"}
    assert {answer(k)["code"] for k in CALLS if k.startswith("refused.")} <= listed
    assert len(ids(REFUSALS)) == len(set(ids(REFUSALS)))


SUMMARIES = load("summaries.json")["cases"]


@pytest.mark.parametrize("case", SUMMARIES, ids=ids(SUMMARIES))
def test_summaries_hold_nothing_the_model_must_not_see(case: dict[str, Any]) -> None:
    summary = case["summary"]
    text = json.dumps(summary)
    allowed = {summary["case"]["expect"]} if "case" in summary else set()
    assert set(re.findall(r"[0-9a-f]{64}", text)) <= allowed
    assert not re.search(r"effectId|\"facts\"|policy:|payload|bundle|/tmp/", text)
    if "code" in summary:
        given = answer(case["call"]) if "call" in case else case["result"]
        assert "/srv/" not in text
        if summary["outcome"] == "UNKNOWN":
            return
        source = given.get("source", "HOST")
        entry = next(c for c in REFUSALS if c["source"] == source and c["code"] == summary["code"])
        assert summary["category"] == entry["category"]
        if source == "HOST":
            assert (summary["message"] == given["message"]) == entry["hostMessageToModel"]


def test_every_outcome_and_category_has_a_summary() -> None:
    assert {c["summary"]["outcome"] for c in SUMMARIES} == {"OK", "COMMITTED", "REFUSED", "UNKNOWN"}
    covered = {c["summary"].get("category") for c in SUMMARIES} - {None}
    assert covered == {c["category"] for c in REFUSALS}


def test_an_effect_status_shows_the_persons_decision() -> None:
    def status(label: str) -> str:
        return str(next(e["status"] for e in answer(label)["effects"] if e["kind"] == "call_tool"))

    assert status("case.effect_waiting") == "AWAIT_CONFIRMATION"
    assert status("case.effect_confirmed") == "DISPATCHED"
    assert status("case.effect_rejected") == "REJECTED"


def test_a_lost_write_is_committed_only_when_the_trace_proves_it() -> None:
    lost = load("lost-writes.json")
    sent = lost["sent"]
    for case in lost["cases"]:
        step: dict[str, Any] = next(
            (s for s in case["read"] or [] if s["version"] == sent["version"] + 1), {}
        )
        proven = step.get("traceparent") == sent["traceparent"]
        assert case["outcome"] == ("COMMITTED" if proven else "UNKNOWN"), case["name"]
