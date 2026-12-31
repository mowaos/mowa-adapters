"""The core passes the shared fixtures (T2, T5, T12, T13), and holds where they do not reach."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import pytest
from mowa_adapter_core import (
    TOOLS,
    CaseView,
    Category,
    Committed,
    Handoff,
    History,
    Ok,
    PayloadError,
    Refused,
    Result,
    Unknown,
    category_of,
    handoff_request,
    judge_lost_proposal,
    parse_payload,
    prepare_arguments,
    read_answer,
    reference_of,
    summarize,
    turn_of,
)

ROOT = Path(__file__).parents[2]


def load(name: str) -> Any:
    return json.loads((ROOT / "fixtures" / name).read_text(encoding="utf-8"))


CALLS: dict[str, Any] = load("host/0.15.3.json")["calls"]


def body(label: str) -> Any:
    return copy.deepcopy(CALLS[label]["result"]["structuredContent"])


def result_of(label: str) -> Result:
    return read_answer(CALLS[label]["tool"], body(label), is_error=CALLS[label]["result"]["isError"])


def view_of(label: str) -> CaseView:
    data = body(label)
    return CaseView.model_validate(data.get("case") or data.get("current") or data)


def handoff_of(config: dict[str, Any]) -> Handoff:
    return Handoff(config.get("handoffStates", []), config.get("handoffEffects", []))


def cases(name: str) -> list[Any]:
    return [pytest.param(c, id=c.get("name") or f"{c['source']}:{c['code']}") for c in load(name)["cases"]]


# --- payloads (T2) ---


@pytest.mark.parametrize("case", cases("payloads.json"))
def test_payload(case: dict[str, Any]) -> None:
    if "payload" in case:
        assert parse_payload(case["text"]) == case["payload"]
        return
    with pytest.raises(PayloadError) as caught:
        parse_payload(case["text"])
    assert caught.value.problem == case["reason"]
    refused = prepare_arguments("mowa_start_case", {"payloadJson": case["text"]})
    assert isinstance(refused, Refused) and refused.code == "INVALID_PAYLOAD"


def nested(levels: int) -> str:
    return '{"a":' + "[" * (levels - 1) + "]" * (levels - 1) + "}"


def test_payload_nesting() -> None:
    rule = load("payloads.json")["nesting"]
    parse_payload(nested(rule["allowed"]))
    for levels in (rule["refused"], 200_000):
        with pytest.raises(PayloadError) as caught:
            parse_payload(nested(levels))
        assert caught.value.problem == rule["reason"]


def test_payload_error_names_the_place_but_not_the_content() -> None:
    with pytest.raises(PayloadError) as caught:
        parse_payload('{"secret-key":1,"secret-key":2}')
    assert caught.value.position == 16
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize(
    "text", ["\ufeff{}", '{"a":"\ud800"}', '{"a":"\ud83d\\ude00"}', '{"a":' + "9" * 9999 + "}"]
)
def test_payload_oddities_are_refused(text: str) -> None:
    with pytest.raises(PayloadError):
        parse_payload(text)


def test_payload_agrees_with_the_standard_parser_on_random_texts() -> None:
    """What we accept, `json.loads` reads the same way, with no key lost and no float."""
    rng = random.Random(15)  # noqa: S311
    pieces = [
        "{",
        "}",
        "[",
        "]",
        ",",
        ":",
        '"a"',
        '"b"',
        '"\\u0061"',
        '"\\ud800"',
        "0",
        "-0",
        "1",
        "1.0",
        "1e3",
    ]
    pieces += ["true", "null", "NaN", " ", "\n", '"', "\\", "-", "01"]
    seeds = ['{"a":1,"b":[1,{"a":null}]}', '{"b":{"a":"\\ud83d\\ude00"},"a":[]}', '{"a":[true,false,-7]}']
    accepted = 0

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        assert len({k for k, _ in items}) == len(items)
        return dict(items)

    def forbidden(token: str) -> Any:
        raise AssertionError(token)

    for _ in range(60_000):
        text = rng.choice(seeds)
        for _ in range(rng.randint(1, 3)):
            at = rng.randrange(len(text) + 1)
            text = text[:at] + rng.choice(["", *pieces]) + text[at + rng.randint(0, 2) :]
        try:
            ours = parse_payload(text)
        except PayloadError as err:
            if err.problem == "NOT_JSON":
                with pytest.raises((ValueError, AssertionError)):
                    json.loads(text, parse_constant=forbidden)
            continue
        accepted += 1
        assert ours == json.loads(
            text, object_pairs_hook=pairs, parse_float=forbidden, parse_constant=forbidden
        ), text
    assert accepted > 1_000


# --- tools and arguments ---


def test_the_packaged_tools_are_the_fixture() -> None:
    packaged = ROOT / "python/core/src/mowa_adapter_core/tools.json"
    assert packaged.read_bytes() == (ROOT / "fixtures/tools.json").read_bytes()
    assert {t["name"]: t["writes"] for t in load("tools.json")["tools"]} == {
        t.name: t.writes for t in TOOLS.values()
    }


@pytest.mark.parametrize("case", cases("arguments.json"))
def test_arguments(case: dict[str, Any]) -> None:
    ready = prepare_arguments(case["tool"], case["arguments"])
    if case["valid"]:
        expected = dict(case["arguments"])
        if "payloadJson" in expected:
            expected["payload"] = json.loads(expected.pop("payloadJson"))
        assert ready == expected
    else:
        assert isinstance(ready, Refused)
        assert (ready.code, ready.source, ready.category) == ("INVALID_ARGUMENT", "ADAPTER", "FIX_CALL")
        assert ready.message.endswith("Nothing was sent. Correct the call and send it again.")


def test_a_refused_payload_tells_the_model_to_correct_it() -> None:
    refused = prepare_arguments("mowa_start_case", {"payloadJson": '{"tag":"a","tag":"b"}'})
    assert isinstance(refused, Refused)
    summary = summarize(refused)
    assert (summary["code"], summary["category"]) == ("INVALID_PAYLOAD", "FIX_CALL")
    assert summary["message"].endswith("Nothing was sent. Correct payloadJson and call the tool again.")


def test_the_proposal_text_names_exactly_the_refusals_that_may_be_answered_with_another_call() -> None:
    named = {c for c in Category if c.value in TOOLS["mowa_propose"].description}
    assert named == {Category.FIX_CALL, Category.REREAD}


def test_the_payload_text_gives_advice_that_the_parser_accepts() -> None:
    for tool in ("mowa_start_case", "mowa_propose"):
        text = TOOLS[tool].input_schema["properties"]["payloadJson"]["description"]
        assert '"12.50"' in text and "list" in text
    assert parse_payload('{"price":"12.50","tags":["fragile","cold"]}')["tags"] == ["fragile", "cold"]


# --- results ---


@pytest.mark.parametrize("label", CALLS)
def test_every_captured_answer_is_understood(label: str) -> None:
    result = result_of(label)
    if label.startswith("refused."):
        assert isinstance(result, Refused)
        assert (result.source, result.code) == ("HOST", label.removeprefix("refused."))
    else:
        assert isinstance(result, Committed if label.startswith(("start", "propose.")) else Ok)


@pytest.mark.parametrize("case", cases("refusals.json"))
def test_categories(case: dict[str, Any]) -> None:
    assert category_of(case["code"], case["source"]) == case["category"]


def test_a_host_failure_during_a_write_is_not_a_refusal() -> None:
    for code in load("refusals.json")["hostFailures"]["codes"]:
        answer = {"ok": False, "code": code, "message": "The step was not saved, please retry."}
        for tool in TOOLS.values():
            result = read_answer(tool.name, answer, is_error=True)
            assert isinstance(result, Unknown if tool.writes else Refused)


def without(data: Any, *path: str) -> Any:
    target = data
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return data


def test_an_unreadable_answer_is_unknown_on_a_write_and_a_refusal_on_a_read() -> None:
    bad: Any
    wrong_type = body("start")
    wrong_type["case"]["version"] = "1"
    for bad in (
        None,
        [],
        {},
        without(body("start"), "case", "expect"),
        without(body("start"), "ok"),
        wrong_type,
    ):
        result: Result = read_answer("mowa_start_case", bad, is_error=False)
        assert isinstance(result, Unknown) and result.code == "INCOMPATIBLE_HOST"
    assert isinstance(read_answer("mowa_start_case", body("start"), is_error=True), Unknown)
    assert isinstance(read_answer("mowa_propose", body("refused.STALE"), is_error=False), Unknown)
    for bad in (None, {}, without(body("actions.waiting"), "actions")):
        result = read_answer("mowa_list_actions", bad, is_error=False)
        assert isinstance(result, Refused)
        assert (result.code, result.source, result.category) == ("INCOMPATIBLE_HOST", "ADAPTER", "OPERATOR")


def test_an_unreadable_answer_does_not_repeat_host_data() -> None:
    data = body("actions.waiting")
    data["facts"] = {"policy:budget": ["planted-secret"]}
    result = read_answer("mowa_list_actions", data, is_error=False)
    assert isinstance(result, Refused) and "planted-secret" not in repr(result)


@pytest.mark.parametrize("case", cases("lost-writes.json"))
def test_lost_writes(case: dict[str, Any]) -> None:
    sent = load("lost-writes.json")["sent"]
    base = body("case.effect_confirmed")
    step = base["steps"][-1]
    history = None
    if case["read"] is not None:
        history = History.model_validate({**base, "steps": [step | s for s in case["read"]]})
    result = judge_lost_proposal(history, sent_version=sent["version"], traceparent=sent["traceparent"])
    assert result.outcome == case["outcome"]
    if isinstance(result, Committed):
        assert result.step.version == sent["version"] + 1
    else:
        assert (result.current is None) == (history is None)


# --- turns (T5) and summaries (T12, T13) ---


@pytest.mark.parametrize("case", cases("turn.json"))
def test_turn(case: dict[str, Any]) -> None:
    if isinstance(case["view"], str):
        view = view_of(case["view"])
    else:
        view = CaseView.model_validate(body("actions.waiting") | case["view"])
    assert turn_of(view, handoff_of(case["config"])) == case["turn"]


@pytest.mark.parametrize("case", cases("handoff.json"))
def test_reference_and_handoff(case: dict[str, Any]) -> None:
    view = view_of(case["view"])
    assert reference_of(view, handoff_of(case["config"])) == case["reference"]
    if "handoff" in case:
        assert handoff_request(view) == case["handoff"]


def test_handoff_refuses_one_string() -> None:
    with pytest.raises(TypeError):
        Handoff("proposed")


def described(result: dict[str, Any]) -> Result:
    current = view_of(result["current"]) if "current" in result else None
    if result["outcome"] == "UNKNOWN":
        return Unknown(result["code"], result.get("message", ""), current)
    return Refused(result["code"], result["message"], result["source"], current)


@pytest.mark.parametrize("case", cases("summaries.json"))
def test_summaries(case: dict[str, Any]) -> None:
    result = result_of(case["call"]) if "call" in case else described(case["result"])
    assert summarize(result, handoff_of(case["config"])) == case["summary"]


def plant(value: Any) -> Any:
    """Add an unknown field to every object, and secrets to facts and payloads."""
    if isinstance(value, list):
        return [plant(v) for v in value]
    if isinstance(value, dict):
        planted = {k: plant(v) for k, v in value.items() if k not in ("facts", "payload")}
        if "facts" in value:
            planted["facts"] = {"planted-secret": "planted-secret"}
        if "payload" in value:
            planted["payload"] = {"planted-secret": "planted-secret"}
        return planted | {"newHostField": "planted-secret"}
    return value


@pytest.mark.parametrize("label", CALLS)
def test_new_fields_facts_and_payloads_never_reach_the_model_or_a_repr(label: str) -> None:
    call = CALLS[label]
    result = read_answer(call["tool"], plant(body(label)), is_error=call["result"]["isError"])
    assert result.outcome == result_of(label).outcome
    assert "planted-secret" not in json.dumps(summarize(result))
    assert "planted-secret" not in repr(result)
