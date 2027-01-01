"""The OpenAI Agents profile against the real host, with a scripted model (O1 to O16)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import scripted_openai
from agents import (
    Agent,
    MaxTurnsExceeded,
    RunConfig,
    Runner,
    RunState,
    SQLiteSession,
    UserError,
    function_tool,
    set_trace_processors,
)
from agents.lifecycle import RunHooksBase
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from agents.tracing import TracingProcessor
from hosts import PACKAGE, PASS, Host, Remote
from mowa_adapter_core import TOOLS, CaseView, Committed, History, MowaClient, Ok, Result, Turn, reference_of
from mowa_openai_agents import Mowa, MowaOperatorError, Outcome, runner
from scripted_openai import HANDOFF

WRITES = {"mowa_propose", "mowa_start_case"}
DONE = [assistant_message("done")]
MOVE = "PROPOSE_TOOL_CALL"
SECRET = "planted-payload"  # noqa: S105


class Spans(TracingProcessor):
    """Keeps the spans here, so that no test can send any."""

    def __init__(self) -> None:
        self.kept: list[Any] = []

    def on_trace_start(self, trace: Any) -> None: ...
    def on_trace_end(self, trace: Any) -> None: ...
    def on_span_start(self, span: Any) -> None: ...
    def on_span_end(self, span: Any) -> None:
        self.kept.append(span.export())

    def shutdown(self) -> None: ...
    def force_flush(self) -> None: ...


@pytest.fixture(autouse=True)
def spans() -> Iterator[Spans]:
    kept = Spans()
    set_trace_processors([kept])
    yield kept
    set_trace_processors([])


async def start(client: MowaClient) -> dict[str, Any]:
    result = await client.call("mowa_start_case", {})
    assert isinstance(result, Committed)
    return reference_of(result.case, HANDOFF)


def propose(ref: Any, event: str = "PROPOSE_TOOL_CALL", call: str = "c1", **more: Any) -> Any:
    given = {"caseId": ref["caseId"], "event": event, "expect": ref["expect"], **more}
    return function_call("mowa_propose", given, call_id=call)


def newest(event: str) -> Any:
    """A proposal with the newest `expect` in the conversation."""

    def respond(call: Any) -> Any:
        text = json.dumps(call.input, default=str)
        case_id = re.findall(r"case-[0-9a-f]{12}", text)[-1]
        expect = re.findall(r'expect\\+": \\+"([0-9a-f]{64})', text)[-1]
        return [propose({"caseId": case_id, "expect": expect}, event, f"c{len(call.input)}")]

    return ModelStep.respond(respond)


def agent_of(mowa: Mowa, *steps: Any, tools: Any = (), **options: Any) -> tuple[Agent[Any], ScriptedModel]:
    model = ScriptedModel(list(steps))
    return Agent(name="a", model=model, tools=[*mowa.tools(**options), *tools]), model


async def events(client: MowaClient, ref: Any) -> list[str]:
    result = await client.call("mowa_get_case", {"caseId": ref["caseId"]})
    assert isinstance(result, Ok) and isinstance(result.data, History)
    return [s.event for s in result.data.steps[1:]]


def answers(items: list[Any]) -> list[dict[str, Any]]:
    said = [i["output"] for i in items if i.get("type") == "function_call_output"]
    return [json.loads(t) for t in said if t.startswith('{"outcome"')]


def codes(items: list[Any]) -> list[str]:
    return [a.get("code", a["outcome"]) for a in answers(items)]


def news(items: list[Any]) -> list[dict[str, Any]]:
    said = [i["content"] for i in items if i.get("role") == "user" and "MO·WA: this is" in i["content"]]
    return [json.loads(t.split("\n", 1)[1]) for t in said]


# --- the whole flow (O1, O2, O11) ---


@pytest.mark.parametrize("keeps", ["session", "history"])
async def test_o1_the_example_flow_from_end_to_end(host: Host, keeps: str) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(mowa, [propose(ref)], newest("REPORT_RESULT"), DONE)
        session = SQLiteSession("t") if keeps == "session" else None
        outcome = await mowa.run(agent, "go", ref, session=session)
        assert outcome.paused and outcome.result is None
        assert outcome.paused["waitingFor"][0] == {"event": "APPROVE_CALL", "allowedActors": ["HUMAN"]}

        async def resume(text: str = "") -> Any:
            more: Any = [{"role": "user", "content": text}] if text else []
            given = more if session else [*outcome.history, *more]
            return await mowa.run(agent, given, outcome.reference, session=session)

        for text in ("", '{"approved": true}', "It is approved."):  # O2
            again = await resume(text)
            assert again.paused == outcome.paused and again.reference == outcome.reference
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 1
        if session:
            assert len(await session.get_items()) == 3  # the input, the call and its answer

        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await resume()  # the effect is still open
        assert outcome.paused and len(model.calls) == 1
        effect = next(e["effectId"] for e in outcome.paused["effects"] if e["kind"] == "call_tool")
        assert not await client.effect_released(ref["caseId"], effect)
        host.person("confirm", effect)
        assert await client.effect_released(ref["caseId"], effect)
        outcome = await resume()

        assert not outcome.paused and outcome.result and outcome.result.final_output == "done"
        assert await events(client, ref) == ["PROPOSE_TOOL_CALL", "APPROVE_CALL", "REPORT_RESULT"]
        assert host.sent("mowa_propose") == 2
        # Paused twice with a newer case in between, and the model still learns of the approval.
        told = news(list(model.calls[-1].input))
        assert len(told) == 1 and [s["event"] for s in told[0]["steps"]] == ["APPROVE_CALL"]
        assert {"kind": "call_tool", "status": "DISPATCHED"} in told[0]["effects"]
        assert effect not in json.dumps([c.input for c in model.calls], default=str)


async def test_a_rejected_effect_is_told(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(mowa, [propose(ref)], DONE)
        outcome = await mowa.run(agent, "go", ref)
        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await mowa.run(agent, outcome.history, outcome.reference)
        assert outcome.paused
        host.person("reject", outcome.paused["effects"][0]["effectId"])
        outcome = await mowa.run(agent, outcome.history, outcome.reference)
        assert outcome.result and len(model.calls) == 2
        assert {"kind": "call_tool", "status": "REJECTED"} in news(outcome.history)[0]["effects"]


async def test_o11_an_ended_case_gets_a_final_answer_without_the_write_tools(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        host.act(ref["caseId"], "CLOSE")
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(mowa, [propose(ref)], DONE, include_start=True)
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.result and outcome.result.final_output == "done" and not outcome.paused
        assert outcome.reference and outcome.reference["turn"] == "ENDED"
        assert {t.name for t in model.calls[0].tools} == set(TOOLS) - WRITES
        assert "not found" in str(outcome.history[-2]) and host.sent("mowa_propose") == 0


# --- other processes and crashes (O3) ---


async def in_a_new_process(host: Host, ref: Any, part: str) -> tuple[int | None, Any]:
    script = Path(scripted_openai.__file__)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(script),
        str(host.folder),
        ref["caseId"],
        part,
        stdout=asyncio.subprocess.PIPE,
        cwd=script.parent,
    )
    out, _ = await process.communicate()
    return process.returncode, json.loads(out) if out else None


async def test_o3_a_run_resumes_in_another_process(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        _, first = await in_a_new_process(host, ref, "start")
        assert first["paused"]["caseId"] == ref["caseId"]
        host.act(ref["caseId"], "REJECT_CALL")
        _, second = await in_a_new_process(host, ref, "resume")
        assert second == {"paused": None, "last": "done"}
        assert await events(client, ref) == ["PROPOSE_TOOL_CALL", "REJECT_CALL"]


async def test_a_crash_after_the_write_does_not_repeat_the_step(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        code, _ = await in_a_new_process(host, ref, "crash")
        assert code == 9 and await events(client, ref) == ["PROPOSE_TOOL_CALL"]
        _, again = await in_a_new_process(host, ref, "start")
        assert again["paused"]["state"] == "proposed"
        assert await events(client, ref) == ["PROPOSE_TOOL_CALL"] and host.sent("mowa_propose") == 1


@pytest.mark.parametrize("already_ran", [False, True])
async def test_going_back_to_before_a_proposal_allows_a_second_one(host: Host, already_ran: bool) -> None:
    """What the README warns about: with the new `expect`, the host can't tell this from a new wish."""

    async def decide(outcome: Outcome) -> tuple[str, Outcome]:
        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await mowa.run(agent, outcome.history, outcome.reference)
        assert outcome.paused
        effect: str = outcome.paused["effects"][0]["effectId"]
        host.person("confirm", effect)
        assert await client.effect_released(ref["caseId"], effect)
        return effect, outcome

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        report = [newest("REPORT_RESULT")] if already_ran else []
        agent, _ = agent_of(mowa, [propose(ref)], *report, DONE)
        outcome = await mowa.run(agent, "go", ref)
        effect = ""
        if already_ran:
            effect, outcome = await decide(outcome)
            before = [MOVE, "APPROVE_CALL", "REPORT_RESULT"]
        else:
            host.act(ref["caseId"], "REJECT_CALL")
            before = [MOVE, "REJECT_CALL"]
        assert (await mowa.run(agent, outcome.history, outcome.reference)).result
        assert await events(client, ref) == before

        # With the state of before the proposal, as also after a crash that lost the later one.
        agent, model = agent_of(mowa, newest(MOVE))
        outcome = await mowa.run(agent, "go", ref)
        assert [s["event"] for s in news(list(model.calls[0].input))[0]["steps"]] == before  # it was told
        assert await events(client, ref) == [*before, MOVE]
        assert outcome.paused and outcome.paused["state"] == "proposed"  # and a person must decide again
        if already_ran:
            assert (await decide(outcome))[0] != effect


# --- handoffs and agents as tools (O4, O9) ---


async def test_o4_a_handoff_beside_the_write_still_pauses(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        other, theirs = agent_of(mowa, DONE)
        other.name = "b"
        agent, _ = agent_of(mowa, [propose(ref), function_call("transfer_to_b", {}, call_id="h")])
        agent.handoffs = [other]
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.paused and not theirs.calls and codes(outcome.history) == ["COMMITTED"]


async def test_an_agent_that_was_handed_the_run_can_write(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        other, _ = agent_of(mowa, [propose(ref)])
        other.name = "b"
        agent, _ = agent_of(mowa, [function_call("transfer_to_b", {}, call_id="h")])
        agent.handoffs = [other]
        assert (await mowa.run(agent, "go", ref)).paused
        assert await events(client, ref) == ["PROPOSE_TOOL_CALL"]


async def test_o9_an_agent_used_as_a_tool_sends_nothing_and_stops_the_run(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        inner, _ = agent_of(mowa, [propose(ref)], DONE)
        ask = inner.as_tool("ask", "Ask.")
        agent, model = agent_of(mowa, [function_call("ask", {"input": "x"}, call_id="n")], DONE, tools=[ask])
        with pytest.raises(MowaOperatorError, match="Use a handoff"):
            await mowa.run(agent, "go", ref)
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 0


async def test_o9_the_sdks_own_runner_sends_nothing(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa, another = Mowa(client, HANDOFF), Mowa(client, HANDOFF)
        agent, _ = agent_of(mowa, DONE, [propose(ref)], [propose(ref)])
        await mowa.run(agent, "go", ref)  # leaves nothing behind that would let the next one through
        with pytest.raises(UserError, match="Nothing was sent"):
            await Runner.run(agent, "go")
        with pytest.raises(UserError, match="Nothing was sent"):
            await another.run(agent, "go", ref)
        assert host.sent("mowa_propose") == 0


# --- several calls in one message (O5, O6), and what may be sent (O13) ---


async def test_o5_only_the_first_write_of_a_message_is_sent(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        three = [propose(ref, "NOTE", f"n{i}") for i in range(3)]
        agent, _ = agent_of(mowa, three, newest("NOTE"), DONE)
        outcome = await mowa.run(agent, "go", ref)
        assert codes(outcome.history) == ["COMMITTED", "STALE", "STALE", "COMMITTED"]
        assert "one proposal" in answers(outcome.history)[1]["message"]
        assert host.sent("mowa_propose") == 2 and await events(client, ref) == ["NOTE", "NOTE"]


@pytest.mark.parametrize("milliseconds", [0, 1, 3, 6, 40])
async def test_o6_a_failing_neighbour_does_not_lose_the_step(host: Host, milliseconds: int) -> None:
    @function_tool(failure_error_function=None)
    async def bad() -> str:
        await asyncio.sleep(milliseconds / 1000)
        raise ValueError("boom")

    async with host.client() as client:
        ref = await start(client)
        heard: list[Result] = []
        mowa = Mowa(client, HANDOFF, on_result=lambda _, result: heard.append(result))
        broken = [propose(ref, "NOTE"), function_call("bad", {}, call_id="b")]
        agent, model = agent_of(mowa, broken, DONE, tools=[bad])
        with pytest.raises(UserError, match="boom"):
            await mowa.run(agent, "go", ref, session=SQLiteSession("t"))
        # Known before `run` has ended, whatever the SDK did to the call.
        assert [r.outcome for r in heard] == ["COMMITTED"] and await events(client, ref) == ["NOTE"]
        outcome = await mowa.run(agent, "again", ref, session=SQLiteSession("t"))
        assert [s["event"] for s in news(list(model.calls[-1].input))[0]["steps"]] == ["NOTE"]
        assert outcome.result and host.sent("mowa_propose") == 1


@pytest.mark.parametrize("problem", ["UNKNOWN", "on_result failed"])
async def test_o6_a_problem_beside_a_failing_neighbour_needs_an_operator(host: Host, problem: str) -> None:
    def fail(tool: str, result: Result) -> None:
        if problem != "UNKNOWN":
            raise ValueError("ours")

    @function_tool(failure_error_function=None)
    async def bad() -> str:
        await asyncio.sleep(0.003)
        raise ValueError("boom")

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF, on_result=fail)
        broken = [propose(ref, "NOTE"), function_call("bad", {}, call_id="b")]
        agent, _ = agent_of(mowa, lose(host, *broken) if problem == "UNKNOWN" else broken, tools=[bad])
        with pytest.raises(MowaOperatorError, match=problem) as raised:
            await mowa.run(agent, "go", ref)
        assert isinstance(raised.value.__cause__, UserError)
        assert raised.value.outcome.reference == ref  # the conversation lacks the answer


async def test_a_cancelled_run_waits_for_its_write(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        heard: list[Result] = []
        mowa = Mowa(client, HANDOFF, on_result=lambda _, result: heard.append(result))
        agent, _ = agent_of(mowa, [propose(ref, "NOTE")], DONE)
        host.fault("mowa_propose", "hold:0.3")
        run = asyncio.create_task(mowa.run(agent, "go", ref))
        while host.sent("mowa_propose") == 0:
            await asyncio.sleep(0.005)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        assert [r.outcome for r in heard] == ["COMMITTED"]


async def test_o13_bad_arguments_and_other_cases_are_refused(host: Host) -> None:
    async with host.client() as client:
        ref, other = await start(client), await start(client)
        mowa = Mowa(client, HANDOFF)
        twice = f'{{"caseId":"{other["caseId"]}","caseId":"{ref["caseId"]}","event":"NOTE"}}'
        bad = [
            function_call("mowa_propose", text, call_id=f"b{i}")
            for i, text in enumerate(["not json", "[1]", twice])
        ]
        elsewhere = [propose(other, "NOTE", "o")]
        extra = [propose(ref, "NOTE", "x", actor="HUMAN")]
        look = [function_call("mowa_get_case", {"caseId": other["caseId"]}, call_id="g")]
        agent, _ = agent_of(mowa, bad, elsewhere, extra, look, [propose(ref, "NOTE")], DONE)
        outcome = await mowa.run(agent, "go", ref)
        assert codes(outcome.history) == ["INVALID_ARGUMENT"] * 5 + ["OK", "COMMITTED"]
        assert outcome.reference and outcome.reference["caseId"] == ref["caseId"]
        assert host.sent("mowa_propose") == 1 and await events(client, other) == []


async def test_an_agent_can_start_the_case_and_is_then_bound_to_it(host: Host) -> None:
    async with host.client() as client:
        begin: list[Any] = [function_call("mowa_start_case", {}, call_id=f"s{i}") for i in range(2)]
        more = [function_call("mowa_start_case", {}, call_id="again")]
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of(mowa, begin, more, newest("PROPOSE_TOOL_CALL"), include_start=True)
        outcome = await mowa.run(agent, "go")
        assert codes(outcome.history) == ["COMMITTED", "STALE", "INVALID_ARGUMENT", "COMMITTED"]
        assert outcome.paused and outcome.reference and host.sent("mowa_start_case") == 1
        assert outcome.reference["caseId"] == outcome.paused["caseId"]


# --- what the model has been told (OA-16, OA-17) ---


async def test_steps_seen_only_as_a_state_are_still_news(host: Host) -> None:
    """A list of moves shows where the case is, not how it got there."""
    async with host.client() as client:
        ref = await start(client)

        def meanwhile(call: Any) -> Any:
            host.act(ref["caseId"], "CLOSE")
            return [function_call("mowa_list_actions", {"caseId": ref["caseId"]}, call_id="l")]

        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of(mowa, ModelStep.respond(meanwhile), DONE, DONE, DONE)
        outcome = await mowa.run(agent, "go", ref)
        assert answers(outcome.history)[0]["case"]["turn"] == "ENDED" and outcome.reference == ref
        outcome = await mowa.run(agent, outcome.history, outcome.reference)
        assert [s["event"] for s in news(outcome.history)[0]["steps"]] == ["CLOSE"]
        outcome = await mowa.run(agent, outcome.history, outcome.reference)
        assert len(news(outcome.history)) == 1  # told once


async def test_an_effect_that_changed_without_a_step_is_news(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        result = await client.call(
            "mowa_propose", {**{k: ref[k] for k in ("caseId", "expect")}, "event": MOVE}
        )
        assert isinstance(result, Committed)
        host.act(ref["caseId"], "APPROVE_CALL")
        listed = await client.call("mowa_list_actions", {"caseId": ref["caseId"]})
        assert isinstance(listed, Ok) and isinstance(listed.data, CaseView)
        known = reference_of(listed.data, HANDOFF)  # the model knows of the approval, not of what follows
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of(mowa, DONE)
        outcome = await mowa.run(agent, "go", known)
        assert outcome.paused
        host.person("confirm", outcome.paused["effects"][0]["effectId"])
        outcome = await mowa.run(agent, "go", outcome.reference)
        told = news(outcome.history)[0]
        assert told["steps"] == [] and {"kind": "call_tool", "status": "DISPATCHED"} in told["effects"]
        assert outcome.reference and outcome.reference["version"] == known["version"]


# --- problems and limits (O7, O12) ---


def lose(host: Host, *calls: Any) -> Any:
    """Sends the calls, loses the answer to the write, and hides the proof that it was recorded."""

    def respond(call: Any) -> Any:  # here, because each fault works once and `run` reads the case first
        host.fault("mowa_propose", "internal")
        host.fault("mowa_get_case", "no_trace")
        return list(calls)

    return ModelStep.respond(respond)


@pytest.mark.parametrize("keeps", ["session", "history"])
async def test_o7_a_lost_write_needs_an_operator_and_is_not_repeated(host: Host, keeps: str) -> None:
    async with host.client() as client:
        ref = await start(client)
        session = SQLiteSession("t") if keeps == "session" else None
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(mowa, lose(host, propose(ref)), DONE)
        with pytest.raises(MowaOperatorError, match="UNKNOWN") as raised:
            await mowa.run(agent, "go", ref, session=session)
        outcome = raised.value.outcome
        kept = await session.get_items() if session else outcome.history
        assert answers(list(kept))[0]["outcome"] == "UNKNOWN" and outcome.reference == {**ref}
        for _ in range(2):
            given: Any = [] if session else outcome.history
            again = await mowa.run(agent, given, outcome.reference, session=session)
            assert again.paused and again.paused["state"] == "proposed"
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 1

        host.act(ref["caseId"], "REJECT_CALL")
        await mowa.run(agent, given, outcome.reference, session=session)
        steps = news(list(model.calls[-1].input))[0]["steps"]
        assert [s["event"] for s in steps] == ["PROPOSE_TOOL_CALL", "REJECT_CALL"]


@pytest.mark.parametrize("problem", ["facts", "callback", "unreadable", "unreadable_later", "stuck"])
async def test_problems_raise_with_what_is_needed_to_go_on(
    host: Host, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    def fail(tool: str, result: Result) -> None:
        if problem == "callback":
            raise ValueError(SECRET)

    def before(call: Any) -> Any:
        if problem == "facts":
            host.facts.write_text("not json")
        if problem == "unreadable_later":
            host.fault("mowa_list_actions", "new_code")
        return [propose(ref, "NOTE")]

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF, on_result=fail)
        agent, model = agent_of(mowa, ModelStep.respond(before), DONE)
        if problem == "unreadable":
            host.fault("mowa_get_case", "new_code")
        if problem == "stuck":  # the example flow cannot get stuck
            monkeypatch.setattr(runner, "turn_of", lambda *_: Turn.STUCK)
        with pytest.raises(MowaOperatorError) as raised:
            await mowa.run(agent, "go", ref)
        text, outcome = str(raised.value), raised.value.outcome
        assert "/srv/host" not in text and SECRET not in text and str(host.folder) not in text
        assert outcome.reference and outcome.reference["caseId"] == ref["caseId"]
        assert outcome.history[0] == {"role": "user", "content": "go"}
        asked = 0 if problem in ("unreadable", "stuck") else 1
        assert len(model.calls) == asked and len(answers(outcome.history)) <= asked
        if problem in ("callback", "facts"):
            assert len(answers(outcome.history)) == 1


async def test_o12_the_turn_limit_after_a_write_does_not_lose_the_pause(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa, session = Mowa(client, HANDOFF), SQLiteSession("t")
        agent, model = agent_of(mowa, [propose(ref)], DONE)
        with pytest.raises(MaxTurnsExceeded):
            await mowa.run(agent, "go", ref, session=session, max_turns=1)
        assert (await mowa.run(agent, [], ref, session=session)).paused
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 1


@pytest.mark.parametrize("lost", [False, True])
async def test_an_agent_that_stops_after_a_tool_still_reports_the_pause(host: Host, lost: bool) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of(mowa, lose(host, propose(ref)) if lost else [propose(ref)])
        agent.tool_use_behavior = "stop_on_first_tool"
        if lost:
            with pytest.raises(MowaOperatorError, match="UNKNOWN"):
                await mowa.run(agent, "go", ref)
        else:
            outcome = await mowa.run(agent, "go", ref)
            assert outcome.paused and outcome.result


# --- the SDK's own approval step (O8) ---


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_o8_the_sdks_approval_only_decides_whether_to_send(host: Host, decision: str) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(mowa, [propose(ref)], DONE, needs_approval=True)
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.result and len(outcome.result.interruptions) == 1 and not outcome.paused
        assert host.sent("mowa_propose") == 0 and outcome.reference == ref

        state: Any = await RunState.from_string(agent, outcome.result.to_state().to_string())
        getattr(state, decision)(state.get_interruptions()[0])
        outcome = await mowa.run(agent, state, outcome.reference)
        if decision == "approve":
            assert outcome.paused and len(model.calls) == 1  # the case still waits for a person at the host
            assert codes(outcome.history) == ["COMMITTED"] and outcome.history[0]["content"] == "go"  # type: ignore[typeddict-item]
            assert (await mowa.run(agent, outcome.history, outcome.reference)).paused
        else:
            assert not outcome.paused and outcome.result
        assert host.sent("mowa_propose") == (decision == "approve")


async def test_o8_another_tools_approval_beside_the_write(host: Host) -> None:
    ran: list[int] = []

    @function_tool(needs_approval=True)
    def delete_file() -> str:
        ran.append(1)
        return "deleted"

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        both = [propose(ref), function_call("delete_file", {}, call_id="d")]
        agent, model = agent_of(mowa, both, DONE, DONE, tools=[delete_file])
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.paused and outcome.result and outcome.result.interruptions and not ran
        state: Any = await RunState.from_string(agent, outcome.result.to_state().to_string())
        host.act(ref["caseId"], "REJECT_CALL")  # before the application resumes
        state.approve(state.get_interruptions()[0])
        outcome = await mowa.run(agent, state, outcome.reference)
        assert ran == [1] and outcome.result and host.sent("mowa_propose") == 1
        # A saved state takes no new message, so the next run tells the model of the rejection.
        assert not news(list(model.calls[1].input))
        outcome = await mowa.run(agent, outcome.history, outcome.reference)
        assert [s["event"] for s in news(outcome.history)[0]["steps"]] == ["REJECT_CALL"]


async def test_o8_an_approved_write_in_a_nested_agent_is_not_sent(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        inner, _ = agent_of(mowa, [propose(ref)], DONE, needs_approval=True)
        ask = inner.as_tool("ask", "Ask.")
        agent, _ = agent_of(mowa, [function_call("ask", {"input": "x"}, call_id="n")], DONE, tools=[ask])
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.result and outcome.result.interruptions
        state: Any = outcome.result.to_state()
        state.approve(state.get_interruptions()[0])
        with pytest.raises(MowaOperatorError, match="Use a handoff"):
            await mowa.run(agent, state, outcome.reference)
        assert host.sent("mowa_propose") == 0


# --- sharing, hooks and server-kept conversations (O10, O15, O16) ---


async def test_o10_two_runs_share_one_agent(host: Host) -> None:
    async with host.client() as client:
        refs = {"first": await start(client), "second": await start(client)}
        mowa = Mowa(client, HANDOFF)

        def respond(call: Any) -> Any:
            word = "first" if "first" in json.dumps(call.input, default=str) else "second"
            return [propose(refs[word], call=word)]

        agent, _ = agent_of(mowa, *[ModelStep.respond(respond)] * 2)
        ended = await asyncio.gather(*(mowa.run(agent, word, ref) for word, ref in refs.items()))
        assert [o.paused and o.paused["caseId"] for o in ended] == [r["caseId"] for r in refs.values()]


async def test_o15_conversations_kept_by_the_server_are_refused(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(mowa, [propose(ref)], needs_approval=True)
        for option in ("conversation_id", "previous_response_id", "auto_previous_response_id"):
            with pytest.raises(TypeError):
                await mowa.run(agent, "go", ref, **{option: "x"})  # type: ignore[arg-type]
        assert not model.calls
        state = (await Runner.run(agent, "go", conversation_id="conv_x")).to_state()
        state.approve(state.get_interruptions()[0])
        with pytest.raises(UserError, match="OA-20"):
            await mowa.run(agent, state, ref)
        assert host.sent("mowa_propose") == 0


async def test_o16_the_applications_hooks_are_called(host: Host) -> None:
    names = [n for n in vars(RunHooksBase) if n.startswith("on_")]
    heard: list[str] = []

    def hears(name: str) -> Any:
        async def hook(self: Any, *args: Any, **kwargs: Any) -> None:
            heard.append(name)

        return hook

    hooks: Any = type("Hooks", (RunHooksBase,), {n: hears(n) for n in names})()
    assert set(names) <= set(vars(runner._Guard))  # a hook that a new SDK adds must be passed on too

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        other, _ = agent_of(mowa, DONE)
        other.name = "b"
        agent, _ = agent_of(mowa, [propose(ref, "NOTE")], [function_call("transfer_to_b", {}, call_id="h")])
        agent.handoffs = [other]
        await mowa.run(agent, "go", ref, hooks=hooks)
        assert set(heard) == set(names) and heard.count("on_llm_start") == 3


# --- what is kept and traced (O14) ---


@pytest.mark.parametrize("sensitive", [False, True])
async def test_o14_nothing_private_is_kept_or_traced(remote: Remote, spans: Spans, sensitive: bool) -> None:
    host = remote.host
    host.set_facts({**PASS, "planted": "planted-fact"})
    async with remote.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF, trace_sensitive_data=sensitive)
        first = [propose(ref, payloadJson=json.dumps({"note": SECRET}))]
        agent, _ = agent_of(mowa, first, newest("REPORT_RESULT"), needs_approval=True)
        session = SQLiteSession("t")
        config = RunConfig(workflow_name="ours")
        outcome = await mowa.run(agent, "go", ref, session=session, run_config=config)
        assert config.tool_not_found_behavior == "raise_error"  # the application's object is not changed
        assert outcome.result
        state: Any = outcome.result.to_state()
        saved = state.to_string()
        state.approve(state.get_interruptions()[0])
        outcome = await mowa.run(agent, state, outcome.reference, session=session)
        host.act(ref["caseId"], "APPROVE_CALL")
        paused = await mowa.run(agent, [], outcome.reference, session=session)
        assert paused.paused
        effect = paused.paused["effects"][0]["effectId"]
        host.person("confirm", effect)
        outcome = await mowa.run(agent, [], outcome.reference, session=session)
        assert outcome.result and outcome.result.interruptions
        saved += outcome.result.to_state().to_string() + json.dumps(await session.get_items())
        traced = json.dumps(spans.kept, default=str)
        for private in ("agent-token", "planted-fact", "allowlist", "planted-effect", effect):
            assert private not in saved and private not in traced
        assert SECRET in saved and "mowa_propose" in traced
        assert (SECRET in traced) is sensitive


# --- the README ---


async def test_the_readme_quickstart_runs(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(PACKAGE.parent.parent / ".bin"), prepend=os.pathsep)
    host.db = tmp_path / "case.db"
    text = (PACKAGE.parents[4] / "python/openai-agents/README.md").read_text()
    code: dict[str, Any] = {}
    exec(text.split("```python\n")[1].split("```")[0], code)  # noqa: S102
    case: dict[str, Any] = {}
    acted: list[int] = []
    original = code["reference_of"]

    def remember(view: Any, handoff: Any) -> Any:
        case.update(original(view, handoff))
        return dict(case)

    code["reference_of"] = remember
    turns = iter(["act", "confirm"])

    def person(_: str) -> str:
        if next(turns) == "act":
            host.act(case["caseId"], "APPROVE_CALL")
        else:
            effect = re.search(r"'effectId': '([0-9a-f]{32})'", capsys.readouterr().out)
            assert effect
            host.person("confirm", effect.group(1))
        return ""

    monkeypatch.setattr("builtins.input", person)
    look = function_call("mowa_list_actions", {}, call_id="l")

    def first(call: Any) -> Any:
        assert case["caseId"] in str(call.input[0])
        return [look.model_copy(update={"arguments": json.dumps({"caseId": case["caseId"]})})]

    model = ScriptedModel([ModelStep.respond(first), newest("PROPOSE_TOOL_CALL"), DONE])
    assert await code["main"](model, lambda: acted.append(1)) == "done" and acted == [1]
