"""The CrewAI profile against the real host, with a scripted model (C1 to C13)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import scripted_crewai
from crewai import Agent, Crew, Task
from crewai.agents.cache.cache_handler import CacheHandler
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.tool_usage_events import ToolUsageFinishedEvent, ToolUsageStartedEvent
from crewai.flow.flow import Flow, listen
from crewai.flow.flow import start as first_step
from crewai.hooks.dispatch import InterceptionPoint, register, unregister
from crewai.tools import BaseTool, tool
from hosts import PACKAGE, PASS, Host, Remote
from mowa_adapter_core import TOOLS, Committed, History, MowaClient, Ok, Result, Turn, reference_of
from mowa_crewai import Mowa, MowaOperatorError, Outcome, runner
from pydantic import BaseModel
from scripted_crewai import HANDOFF, Message, Scripted, Step, agent_of, use

WRITES = {"mowa_propose", "mowa_start_case"}
READS = {"mowa_list_actions", "mowa_get_case", "mowa_list_cases"}
MOVE = "PROPOSE_TOOL_CALL"
SECRET = "planted-payload"  # noqa: S105


class Answer(BaseModel):
    text: str


async def start(client: MowaClient) -> dict[str, Any]:
    result = await client.call("mowa_start_case", {})
    assert isinstance(result, Committed)
    return reference_of(result.case, HANDOFF)


def propose(ref: Any, event: str = MOVE, call: str = "c1", **more: Any) -> Message:
    given = {"caseId": ref["caseId"], "event": event, "expect": ref["expect"], **more}
    return use("mowa_propose", call, given)


def newest(event: str) -> Step:
    """A proposal with the newest `expect` in the conversation."""

    def respond(messages: list[Message]) -> Any:
        text = json.dumps(messages)
        case_id = re.findall(r"case-[0-9a-f]{12}", text)[-1]
        expect = re.findall(r'expect\\+": ?\\+"([0-9a-f]{64})', text)[-1]
        return [propose({"caseId": case_id, "expect": expect}, event, f"c{len(messages)}")]

    return respond


async def events(client: MowaClient, ref: Any) -> list[str]:
    result = await client.call("mowa_get_case", {"caseId": ref["caseId"]})
    assert isinstance(result, Ok) and isinstance(result.data, History)
    return [s.event for s in result.data.steps[1:]]


def roles(messages: list[Message]) -> list[str]:
    return [m["role"] + ("*" if m.get("tool_calls") else "") for m in messages]


def said(messages: list[Message], role: str = "tool") -> list[str]:
    return [m["content"] for m in messages if m["role"] == role]


def answers(messages: list[Message]) -> list[dict[str, Any]]:
    return [json.loads(t) for t in said(messages) if t.startswith('{"outcome"')]


def codes(messages: list[Message]) -> list[str]:
    return [a.get("code", a["outcome"]) for a in answers(messages)]


def news(messages: list[Message]) -> list[dict[str, Any]]:
    return [json.loads(t.split("\n", 1)[1]) for t in said(messages, "user") if "MO·WA: this is" in t]


async def again(mowa: Mowa, agent: Agent, last: Outcome | None, prompt: Any = None, **more: Any) -> Outcome:
    """Resumes with what an application would have stored as JSON."""
    assert last is not None
    kept = json.loads(json.dumps([last.reference, last.history]))
    return await mowa.run(agent, prompt, kept[0], history=kept[1], **more)


# --- the whole flow (C1, C2, C11) ---


@pytest.mark.parametrize("typed", [False, True])
async def test_c1_the_example_flow_from_end_to_end(host: Host, typed: bool) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        last = '{"text": "done"}' if typed else "done"
        agent, model = agent_of([propose(ref)], newest("REPORT_RESULT"), last)
        more: Any = {"response_format": Answer} if typed else {}
        outcome = await mowa.run(agent, "go", ref, **more)
        assert outcome.paused and outcome.result is None
        assert outcome.paused["waitingFor"][0] == {"event": "APPROVE_CALL", "allowedActors": ["HUMAN"]}
        assert roles(outcome.history) == ["user", "assistant*", "tool"]

        for text in (None, '{"approved": true}', "It is approved."):  # C2
            early = await again(mowa, agent, outcome, text, **more)
            assert early.paused == outcome.paused and early.reference == outcome.reference
            assert early.history == outcome.history
        assert len(model._calls) == 1 and host.sent("mowa_propose") == 1

        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await again(mowa, agent, outcome, **more)  # the effect is still open
        assert outcome.paused and len(model._calls) == 1
        effect = next(e["effectId"] for e in outcome.paused["effects"] if e["kind"] == "call_tool")
        assert not await client.effect_released(ref["caseId"], effect)
        host.person("confirm", effect)
        assert await client.effect_released(ref["caseId"], effect)
        outcome = await again(mowa, agent, outcome, **more)

        assert not outcome.paused and outcome.result and outcome.result.raw == last
        assert outcome.result.pydantic == (Answer(text="done") if typed else None)
        assert await events(client, ref) == [MOVE, "APPROVE_CALL", "REPORT_RESULT"]
        assert host.sent("mowa_propose") == 2
        # Paused twice with a newer case in between, and the model still learns of the approval.
        told = news(model._calls[-1])
        assert len(told) == 1 and [s["event"] for s in told[0]["steps"]] == ["APPROVE_CALL"]
        assert {"kind": "call_tool", "status": "DISPATCHED"} in told[0]["effects"]
        assert effect not in json.dumps(outcome.history)
        wanted = ["user", "assistant*", "tool", "user", "assistant*", "tool", "assistant"]
        assert roles(outcome.history) == wanted
        assert roles(model._calls[-1]) == ["system", *wanted[:-1]]
        assert not agent.tools  # the application's agent is as it was
        assert set(model._offered[0]) == set(TOOLS) - {"mowa_start_case"}


async def test_a_rejected_effect_is_told(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of([propose(ref)], "done")
        outcome = await mowa.run(agent, "go", ref)
        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await again(mowa, agent, outcome)
        assert outcome.paused
        host.person("reject", outcome.paused["effects"][0]["effectId"])
        outcome = await again(mowa, agent, outcome)
        assert outcome.result
        assert {"kind": "call_tool", "status": "REJECTED"} in news(outcome.history)[0]["effects"]


async def test_the_offered_tools_are_those_of_the_core(host: Host) -> None:
    def plain(schema: Any) -> Any:
        """Without what CrewAI adds: titles, and None for what may be left out."""
        if isinstance(schema, list):
            return [plain(s) for s in schema]
        if not isinstance(schema, dict):
            return schema
        if "anyOf" in schema:
            (schema,) = [s for s in schema["anyOf"] if s != {"type": "null"}] and [
                {**schema, **next(s for s in schema["anyOf"] if s != {"type": "null"})}
            ]
        dropped = ("title", "anyOf", "default", "additionalProperties", "required")
        return {k: plain(v) for k, v in schema.items() if k not in dropped or isinstance(v, dict)}

    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of("done")
        await Mowa(client, HANDOFF).run(agent, "go", ref, include_start=True)
        offered = model._offered[0]
        assert set(offered) == set(TOOLS)
        for name, ours in TOOLS.items():
            assert offered[name]["description"] == ours.description
            theirs = offered[name]["parameters"].get("properties", {})
            wanted = ours.input_schema.get("properties", {})
            assert set(theirs) == set(wanted)
            for key in wanted:
                assert plain(theirs[key]).get("description") == wanted[key].get("description")
                assert plain(theirs[key]).get("pattern") == wanted[key].get("pattern")


async def test_c11_an_ended_case_gets_a_final_answer_without_the_write_tools(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        host.act(ref["caseId"], "CLOSE")
        agent, model = agent_of([propose(ref)], "done")
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref, include_start=True)
        assert outcome.result and outcome.result.raw == "done" and not outcome.paused
        assert outcome.reference and outcome.reference["turn"] == "ENDED"
        assert set(model._offered[0]) == READS
        assert len(said(outcome.history)) == 1 and await events(client, ref) == ["CLOSE"]


async def test_c11_a_case_that_ends_during_the_run_gets_no_more_writes(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)

        def meanwhile(_: Any) -> Any:
            host.act(ref["caseId"], "CLOSE")
            return [use("mowa_list_actions", "l", {"caseId": ref["caseId"]})]

        agent, _ = agent_of(meanwhile, newest("NOTE"), "done")
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert outcome.result and codes(outcome.history) == ["OK", "STALE"]
        assert host.sent("mowa_propose") == 0


# --- other processes and crashes (C3) ---


async def in_a_new_process(host: Host, ref: Any, part: str) -> tuple[int | None, Any]:
    script = Path(scripted_crewai.__file__)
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
    return process.returncode, json.loads(out) if out else None  # so CrewAI printed nothing beside it


async def test_a_run_resumes_in_another_process(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        _, first = await in_a_new_process(host, ref, "start")
        assert first["paused"]["caseId"] == ref["caseId"]
        host.act(ref["caseId"], "REJECT_CALL")
        _, second = await in_a_new_process(host, ref, "resume")
        assert second == {"paused": None, "last": "done"}
        assert await events(client, ref) == [MOVE, "REJECT_CALL"]


async def test_a_crash_after_the_write_does_not_repeat_the_step(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        code, _ = await in_a_new_process(host, ref, "crash")
        assert code == 9 and await events(client, ref) == [MOVE]
        _, after = await in_a_new_process(host, ref, "start")
        assert after["paused"]["state"] == "proposed"
        assert await events(client, ref) == [MOVE] and host.sent("mowa_propose") == 1


@pytest.mark.parametrize("already_ran", [False, True])
async def test_going_back_to_before_a_proposal_allows_a_second_one(host: Host, already_ran: bool) -> None:
    """What the README warns about: with the new `expect`, the host can't tell this from a new wish."""

    async def decide(outcome: Outcome) -> tuple[str, Outcome]:
        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await again(mowa, agent, outcome)
        assert outcome.paused
        effect: str = outcome.paused["effects"][0]["effectId"]
        host.person("confirm", effect)
        assert await client.effect_released(ref["caseId"], effect)
        return effect, outcome

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        report = [newest("REPORT_RESULT")] if already_ran else []
        agent, _ = agent_of([propose(ref)], *report, "done")
        outcome = await mowa.run(agent, "go", ref)
        effect = ""
        if already_ran:
            effect, outcome = await decide(outcome)
            before = [MOVE, "APPROVE_CALL", "REPORT_RESULT"]
        else:
            host.act(ref["caseId"], "REJECT_CALL")
            before = [MOVE, "REJECT_CALL"]
        assert (await again(mowa, agent, outcome)).result
        assert await events(client, ref) == before

        # With the state of before the proposal, as also after a crash that lost the later one.
        agent, model = agent_of(newest(MOVE))
        outcome = await mowa.run(agent, "go", ref)
        assert [s["event"] for s in news(model._calls[0])[0]["steps"]] == before  # it was told
        assert await events(client, ref) == [*before, MOVE]
        assert outcome.paused and outcome.paused["state"] == "proposed"  # and a person must decide again
        if already_ran:
            assert (await decide(outcome))[0] != effect


async def test_c3_a_provider_error_after_a_write_does_not_repeat_it(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of([propose(ref, "NOTE")], RuntimeError("provider down"), "done")
        with pytest.raises(RuntimeError, match="provider down") as raised:
            await mowa.run(agent, "go", ref)
        outcome = Outcome.from_error(raised.value)
        assert outcome and codes(outcome.history) == ["COMMITTED"] and len(model._calls) == 2
        assert outcome.reference and outcome.reference["version"] == 1
        outcome = await again(mowa, agent, outcome)
        assert outcome.result and codes(model._calls[-1]) == ["COMMITTED"] and not news(model._calls[-1])
        assert model._calls[-1][-1]["role"] == "user" and "Go on" in model._calls[-1][-1]["content"]
        assert await events(client, ref) == ["NOTE"]


# --- a run that is cut off (C4) ---


@pytest.mark.parametrize("way", ["cancel", "wait_for", "max_execution_time"])
@pytest.mark.parametrize("late", ["neighbour", "write"])
async def test_c4_a_run_that_is_cut_off_does_nothing_more(host: Host, way: str, late: str) -> None:
    done = threading.Event()

    @tool
    def slow() -> str:
        """Takes a while."""
        time.sleep(1.5 if late == "neighbour" else 0)
        done.set()
        return "slow"

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        more: Any = {"max_execution_time": 1} if way == "max_execution_time" else {}
        both = [use("slow", "s", {}), propose(ref, "NOTE")]
        agent, model = agent_of(both, newest("NOTE"), newest("NOTE"), tools=[slow], **more)
        if late == "write":
            host.fault("mowa_propose", "hold:1.3")
        run = asyncio.create_task(mowa.run(agent, "go", ref))
        while host.sent("mowa_propose") == 0:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.1)
        if way == "cancel":
            run.cancel()
        with pytest.raises((asyncio.CancelledError, TimeoutError)) as raised:
            await (asyncio.wait_for(run, 0.05) if way == "wait_for" else run)
        outcome = Outcome.from_error(raised.value)
        assert outcome and codes(outcome.history) == ["COMMITTED"]
        assert roles(outcome.history) == ["user", "assistant*", "tool", "tool"]
        assert ("interrupted" in str(said(outcome.history))) is (late == "neighbour")
        assert outcome.reference and outcome.reference["version"] == 1

        await asyncio.to_thread(done.wait, 5)
        await asyncio.sleep(0.7)  # CrewAI's thread would now call the model again
        assert len(model._calls) == 1 and host.sent("mowa_propose") == 1
        model._steps = ["done"]
        assert (await again(mowa, agent, outcome)).result and await events(client, ref) == ["NOTE"]


async def test_c4_a_tool_call_after_the_end_is_not_sent(host: Host) -> None:
    """A neighbour can hold a thread, so that a proposal starts only after the run is over."""
    kept: list[BaseTool] = []

    async with host.client() as client:
        ref = await start(client)

        def grab(context: Any) -> None:
            kept.extend(context.executor.original_tools)

        register(InterceptionPoint.PRE_MODEL_CALL, grab)
        try:
            agent, _ = agent_of("done")
            await Mowa(client, HANDOFF).run(agent, "go", ref)
        finally:
            unregister(InterceptionPoint.PRE_MODEL_CALL, grab)
        late = next(t for t in kept if t.name == "mowa_propose")
        given = {"caseId": ref["caseId"], "event": "NOTE", "expect": ref["expect"]}
        assert "This run is over" in await asyncio.to_thread(late.run, **given)
        assert "This run is over" in late.run(**given)  # it doesn't need the event loop, which may be gone
        assert host.sent("mowa_propose") == 0


async def test_c4_an_interrupted_call_does_not_get_an_earlier_answer(host: Host) -> None:
    @tool
    def slow() -> str:
        """Takes long."""
        time.sleep(3)
        return "slept"

    async with host.client() as client:
        ref = await start(client)
        agent, _ = agent_of([propose(ref, "NOTE")], [use("slow", "s", {})], tools=[slow])
        with pytest.raises(TimeoutError) as raised:
            async with asyncio.timeout(1.5):
                await Mowa(client, HANDOFF).run(agent, "go", ref)
        outcome = Outcome.from_error(raised.value)
        assert outcome and roles(outcome.history) == ["user", "assistant*", "tool", "assistant*", "tool"]
        first, second = said(outcome.history)
        assert '"COMMITTED"' in first and "interrupted" in second


async def test_what_only_crewai_can_read_is_not_kept(host: Host) -> None:
    def mark(context: Any) -> None:
        """What CrewAI adds for prompt caches, and for Gemini."""
        for message in context.messages:
            message["cache_breakpoint"] = True
            if message.get("tool_calls"):
                message["raw_tool_call_parts"] = [object()]

    async with host.client() as client:
        ref = await start(client)
        agent, _ = agent_of([propose(ref, "NOTE")], "done")
        register(InterceptionPoint.PRE_MODEL_CALL, mark)
        try:
            outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        finally:
            unregister(InterceptionPoint.PRE_MODEL_CALL, mark)
        assert roles(outcome.history) == ["user", "assistant*", "tool", "assistant"]
        assert not {"cache_breakpoint", "raw_tool_call_parts"} & {k for m in outcome.history for k in m}
        json.dumps(outcome.history)


async def test_from_error_knows_nothing_of_other_errors() -> None:
    error = ValueError("other")
    error.__context__ = other = KeyError()
    other.__context__ = error  # a circle must not hang it
    assert Outcome.from_error(error) is None


# --- one write per message, and what may be sent (C5) ---


async def test_c5_only_the_first_write_of_a_message_is_sent(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        three = [propose(ref, "NOTE", f"n{i}") for i in range(3)]
        agent, _ = agent_of(three, newest("NOTE"), "done")
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert sorted(codes(outcome.history)[:3]) == ["COMMITTED", "STALE", "STALE"]
        assert codes(outcome.history)[3:] == ["COMMITTED"] and "one proposal" in str(said(outcome.history))
        assert host.sent("mowa_propose") == 2 and await events(client, ref) == ["NOTE", "NOTE"]


async def test_c5_bad_arguments_and_other_cases_are_refused(host: Host) -> None:
    async with host.client() as client:
        ref, other = await start(client), await start(client)
        fine = propose(ref, "NOTE")["function"]["arguments"]
        twice = fine[:-1] + ', "event": "NOTE"}'
        theirs: list[Step] = [[use("mowa_propose", "b", text)] for text in ("not json", "[1]", "")]
        extra = [propose(ref, "NOTE", "x", actor="HUMAN")]
        look = [use("mowa_get_case", "g", {"caseId": other["caseId"]})]
        ours: list[Step] = [[use("mowa_propose", "b", twice)], [propose(other, "NOTE", "o")], look]
        agent, _ = agent_of(*theirs, extra, *ours, [propose(ref, "NOTE", "b")], "done", max_iter=30)
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert outcome.result and len(said(outcome.history)) == 8
        # CrewAI itself answers the first four. The last one has the id of refused calls.
        assert codes(outcome.history) == ["INVALID_ARGUMENT", "INVALID_ARGUMENT", "OK", "COMMITTED"]
        assert "each name once" in answers(outcome.history)[0]["message"]
        assert other["caseId"] not in answers(outcome.history)[1]["message"]
        assert outcome.reference and outcome.reference["caseId"] == ref["caseId"]
        assert host.sent("mowa_propose") == 1 and await events(client, other) == []


async def test_c5_an_unreadable_call_beside_a_good_one(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        good = propose(ref, "NOTE", "good")
        twice = good["function"]["arguments"][:-1] + ', "event": "NOTE"}'
        both = [use("mowa_propose", "twice", twice), use("mowa_propose", "bad", "{"), good]
        agent, _ = agent_of(both, "done")
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        # The first two read the same to CrewAI, so either can be the one that is sent.
        assert sorted(codes(outcome.history)) == ["COMMITTED", "INVALID_ARGUMENT"]
        assert outcome.result and await events(client, ref) == ["NOTE"]


async def test_the_applications_own_hook_can_change_a_proposal(host: Host) -> None:
    def change(context: Any) -> None:
        if context.tool_name == "mowa_propose":
            context.tool_input["event"] = "NOTE"

    async with host.client() as client:
        ref = await start(client)
        agent, _ = agent_of([propose(ref)], "done")
        register(InterceptionPoint.PRE_TOOL_CALL, change)
        try:
            outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        finally:
            unregister(InterceptionPoint.PRE_TOOL_CALL, change)
        assert outcome.result and await events(client, ref) == ["NOTE"]


async def test_an_agent_can_start_the_case_and_is_then_bound_to_it(host: Host) -> None:
    async with host.client() as client:
        begin = [use("mowa_start_case", f"s{i}", {}) for i in range(2)]
        more = [use("mowa_start_case", "again", {})]
        agent, _ = agent_of(begin, more, newest(MOVE))
        outcome = await Mowa(client, HANDOFF).run(agent, "go", include_start=True)
        found = codes(outcome.history)
        # The second is refused while the first is on its way, or once the run has its case.
        assert found.count("COMMITTED") == 2 and "COMMITTED" in found[:2]
        assert found[2:] == ["INVALID_ARGUMENT", "COMMITTED"]
        assert outcome.paused and outcome.reference and host.sent("mowa_start_case") == 1
        assert outcome.reference["caseId"] == outcome.paused["caseId"]


# --- answers without the check (C6) ---


async def test_c6_a_forced_answer_does_not_hide_the_pause(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of([propose(ref)], "It is approved!", "rejected", max_iter=1)
        mowa = Mowa(client, HANDOFF)
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.paused and outcome.result and outcome.result.raw == "It is approved!"
        assert "approved!" not in json.dumps(outcome.history) and len(model._calls) == 2
        host.act(ref["caseId"], "REJECT_CALL")
        outcome = await again(mowa, agent, outcome)
        assert outcome.result and outcome.result.raw == "rejected" and not outcome.paused


async def test_c6_a_tool_that_ends_the_run_does_not_hide_the_pause(host: Host) -> None:
    @tool(result_as_answer=True)
    def finish() -> str:
        """Ends the run."""
        return "all done"

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of([propose(ref), use("finish", "f", {})], tools=[finish])
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.paused and outcome.result and outcome.result.raw == "all done"
        ref = await start(client)
        # The other way round, CrewAI leaves the proposal out, and the history says so.
        agent, _ = agent_of([use("finish", "f", {}), propose(ref)], tools=[finish])
        outcome = await mowa.run(agent, "go", ref)
        assert not outcome.paused and "interrupted" in said(outcome.history)[1]
        assert outcome.history[-1] == {"role": "assistant", "content": "all done"}


async def test_a_guardrail_repeats_the_answer_but_no_step(host: Host) -> None:
    tried: list[str] = []

    def check(output: Any) -> tuple[bool, Any]:
        tried.append(output.raw)
        return (len(tried) > 1, "nicer, please" if len(tried) == 1 else output.raw)

    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of([propose(ref, "NOTE")], "first", "second", guardrail=check)
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert outcome.result and outcome.result.raw == "second" and tried == ["first", "second"]
        assert codes(model._calls[-1]) == ["COMMITTED"] and await events(client, ref) == ["NOTE"]


# --- sharing (C7, C8, C13) ---


async def test_c7_several_runs_share_one_agent(host: Host) -> None:
    async with host.client() as client:
        refs = {word: await start(client) for word in ("first", "second", "third")}

        def respond(messages: list[Message]) -> Any:
            return [propose(next(r for w, r in refs.items() if w in messages[1]["content"]))]

        agent, _ = agent_of(respond, respond, respond)
        mowa = Mowa(client, HANDOFF)
        ended = await asyncio.gather(*(mowa.run(agent, word, ref) for word, ref in refs.items()))
        assert [o.paused and o.paused["caseId"] for o in ended] == [r["caseId"] for r in refs.values()]
        assert not agent.tools


async def test_an_agent_called_from_a_tool_has_no_mowa_tools(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        inner, theirs = agent_of("inner")

        @tool
        def ask() -> str:
            """Asks another agent."""
            answered = inner.kickoff("x")
            return str(getattr(answered, "raw", answered))

        agent, _ = agent_of([use("ask", "a", {})], "done", tools=[ask])
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert outcome.result and theirs._offered == [{}] and "inner" in said(outcome.history)
        assert "Task: go" not in str(theirs._calls)


async def test_c8_a_read_is_never_answered_from_crewais_cache(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        look = [use("mowa_list_actions", "l", {"caseId": ref["caseId"]})]

        def meanwhile(_: Any) -> Any:
            host.act(ref["caseId"], "CLOSE")
            return look

        agent, _ = agent_of(look, meanwhile, "done")
        agent.set_cache_handler(CacheHandler())
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert [a["case"]["turn"] for a in answers(outcome.history)] == ["READY", "ENDED"]


async def test_c13_in_a_flow_between_two_crews(host: Host) -> None:
    async def crew(answer: str) -> str:
        worker, _ = agent_of(answer)
        task = Task(description="x", expected_output="y", agent=worker)
        ended: Any = await Crew(agents=[worker], tasks=[task]).kickoff_async()
        return str(ended.raw)

    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of([propose(ref, "NOTE")], "noted")

        class Work(Flow[Any]):
            @first_step()
            async def draft(self) -> str:
                return await crew("a draft")

            @listen(draft)
            async def govern(self, draft: str) -> str:
                outcome = await Mowa(client, HANDOFF).run(agent, draft, ref)
                assert outcome.result
                return outcome.result.raw

            @listen(govern)
            async def report(self, text: str) -> str:
                return text + " and " + await crew("reported")

        assert await Work().kickoff_async() == "noted and reported"
        assert "a draft" in str(model._calls[0]) and await events(client, ref) == ["NOTE"]


# --- what the model has been told (CW-17, CW-18) ---


async def test_steps_seen_only_as_a_state_are_still_news(host: Host) -> None:
    """A list of moves shows where the case is, not how it got there."""
    async with host.client() as client:
        ref = await start(client)

        def meanwhile(_: Any) -> Any:
            host.act(ref["caseId"], "CLOSE")
            return [use("mowa_list_actions", "l", {"caseId": ref["caseId"]})]

        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of(meanwhile, "done", "done", "done")
        outcome = await mowa.run(agent, "go", ref)
        assert answers(outcome.history)[0]["case"]["turn"] == "ENDED" and outcome.reference == ref
        outcome = await again(mowa, agent, outcome)
        assert [s["event"] for s in news(outcome.history)[0]["steps"]] == ["CLOSE"]
        outcome = await again(mowa, agent, outcome, "and?")
        assert len(news(outcome.history)) == 1  # told once


@pytest.mark.parametrize("system", [True, False])
async def test_the_request_and_the_news_come_after_the_history(host: Host, system: bool) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of([propose(ref)], "done", "done", use_system_prompt=system)
        outcome = await mowa.run(agent, "first request", ref)
        host.act(ref["caseId"], "REJECT_CALL")
        outcome = await again(mowa, agent, outcome, "second request")
        texts = [str(m["content"]) for m in model._calls[-1]]
        found = [
            next(i for i, t in enumerate(texts) if part in t) for part in ("first", "second", "MO·WA: this")
        ]
        assert found == sorted(found) and found[-1] == len(texts) - 1
        host.act(ref["caseId"], "CLOSE")
        await again(mowa, agent, outcome)
        # Without a system message, CrewAI's request also holds the agent's role.
        assert ("Go on with the case" in str(model._calls[-1])) is not system
        assert "You are careful." in str(model._calls[-1])


async def test_a_long_conversation_that_crewai_shortens(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        full = RuntimeError("maximum context length is 10 tokens")
        agent, model = agent_of(
            [propose(ref, "NOTE")], full, "<summary>it is noted</summary>", "done", "done"
        )
        mowa = Mowa(client, HANDOFF)
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.result and outcome.result.raw == "done" and "it is noted" in str(outcome.history)
        assert roles(outcome.history) == ["user", "assistant"] and await events(client, ref) == ["NOTE"]
        await again(mowa, agent, outcome, "and?")
        assert "it is noted" in str(model._calls[-1])


async def test_long_results_stay_in_the_history(host: Host) -> None:
    @tool
    def read() -> str:
        """Reads a long text."""
        return "word " * 1_800 + "the end"

    async with host.client() as client:
        ref = await start(client)
        agent, _ = agent_of([use("read", "r", {})], "done", tools=[read])
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert said(outcome.history)[0].endswith("the end")


# --- problems (C12) ---


def lose(host: Host, *calls: Message) -> Step:
    """Sends the calls, loses the answer to the write, and hides the proof that it was recorded."""

    def respond(_: Any) -> Any:  # here, because each fault works once and `run` reads the case first
        host.fault("mowa_propose", "internal")
        host.fault("mowa_get_case", "no_trace")
        return list(calls)

    return respond


async def test_c12_a_lost_write_needs_an_operator_and_is_not_repeated(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(lose(host, propose(ref)), "done")
        with pytest.raises(MowaOperatorError, match="UNKNOWN") as raised:
            await mowa.run(agent, "go", ref)
        outcome = raised.value.outcome
        assert Outcome.from_error(raised.value) is outcome
        assert answers(outcome.history)[0]["outcome"] == "UNKNOWN" and outcome.reference == {**ref}
        for _ in range(2):
            outcome = await again(mowa, agent, outcome)
            assert outcome.paused and outcome.paused["state"] == "proposed"
        assert len(model._calls) == 1 and host.sent("mowa_propose") == 1

        host.act(ref["caseId"], "REJECT_CALL")
        await again(mowa, agent, outcome)
        steps = news(model._calls[-1])[0]["steps"]
        assert [s["event"] for s in steps] == [MOVE, "REJECT_CALL"]


async def test_c12_a_lost_write_beside_a_forced_answer_needs_an_operator(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        agent, _ = agent_of(lose(host, propose(ref)), "done", max_iter=1)
        with pytest.raises(MowaOperatorError, match="UNKNOWN"):
            await Mowa(client, HANDOFF).run(agent, "go", ref)


@pytest.mark.parametrize("problem", ["facts", "callback", "unreadable", "unreadable_later", "stuck"])
async def test_problems_raise_with_what_is_needed_to_go_on(
    host: Host, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    def fail(tool: str, result: Result) -> None:
        if problem == "callback":
            raise ValueError(SECRET)

    def before(_: Any) -> Any:
        if problem == "facts":
            host.facts.write_text("not json")
        if problem == "unreadable_later":
            host.fault("mowa_list_actions", "new_code")
        return [propose(ref, "NOTE")]

    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of(before, "done")
        if problem == "unreadable":
            host.fault("mowa_get_case", "new_code")
        if problem == "stuck":  # the example flow cannot get stuck
            monkeypatch.setattr(runner, "turn_of", lambda *_: Turn.STUCK)
        with pytest.raises(MowaOperatorError) as raised:
            await Mowa(client, HANDOFF, on_result=fail).run(agent, "go", ref)
        text, outcome = str(raised.value), raised.value.outcome
        assert "/srv/host" not in text and SECRET not in text and str(host.folder) not in text
        assert outcome.reference and outcome.reference["caseId"] == ref["caseId"]
        asked = 0 if problem in ("unreadable", "stuck") else 1
        assert len(model._calls) == asked and len(answers(outcome.history)) == asked


async def test_an_error_in_the_check_stops_the_run(host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    """CrewAI swallows what a hook raises and calls the model anyway."""

    async def broken(self: Any, *_: Any) -> None:
        raise KeyError("ours")

    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of("done")
        monkeypatch.setattr(runner._Run, "_before_model_call", broken)
        with pytest.raises(KeyError, match="ours") as raised:
            await Mowa(client, HANDOFF).run(agent, "go", ref, history=[{"role": "user", "content": "old"}])
        outcome = Outcome.from_error(raised.value)
        assert outcome and len(outcome.history) == 1 and outcome.reference == ref and not model._calls


async def test_a_pause_before_the_first_model_call_keeps_the_history(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Somebody else proposes between the first look at the case and the first model call."""
    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of("done")

        look = client.call
        seen: list[str] = []

        async def call(name: str, arguments: Any) -> Any:
            seen.append(name)
            if len(seen) == 2:
                await look("mowa_propose", {"caseId": ref["caseId"], "event": MOVE, "expect": ref["expect"]})
            return await look(name, arguments)

        monkeypatch.setattr(client, "call", call)
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert seen == ["mowa_get_case", "mowa_list_actions"]
        assert outcome.paused and outcome.history == [] and outcome.reference == ref and not model._calls


# --- what is refused before the model is called (C10) ---


async def test_c10_what_cannot_be_done_safely_is_refused(host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    @tool
    def mowa_propose() -> str:
        """Ours."""
        return "ours"

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of("done")
        task = Task(description="x", expected_output="y", agent=agent)
        wrong: Any
        for wrong in (Crew(agents=[agent], tasks=[task]), task, Flow()):
            with pytest.raises(TypeError, match=f"not a {type(wrong).__name__}.*One agent, not a crew"):
                await mowa.run(wrong, "go", ref)
        options: Any
        for options, named in (
            ({"planning": True}, "`planning`"),
            ({"checkpoint": True}, "`checkpoint`"),
            ({"tools_requiring_approval": ["mowa_propose"]}, "`tools_requiring_approval`"),
            ({"tools_requiring_approval": ["server_mowa_propose"]}, "`tools_requiring_approval`"),
            ({"tools": [mowa_propose]}, "mowa_propose"),
            ({"native": False}, "function calling"),
            ({"conversational": True}, "conversational"),
        ):
            refused, theirs = agent_of("done", **options)
            with pytest.raises(ValueError, match=named):
                await mowa.run(refused, "go", ref)
            assert not theirs._calls
        monkeypatch.setenv("CREWAI_TRACING_ENABLED", "true")
        with pytest.raises(ValueError, match=r"CREWAI_TRACING_ENABLED=false.*trace_content=True"):
            await mowa.run(agent, "go", ref)
        monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
        from crewai.events.listeners.tracing.utils import reset_tracing_enabled, set_tracing_enabled

        token: Any = set_tracing_enabled(True)  # what a flow with `tracing=True` does
        try:
            with pytest.raises(ValueError, match="`tracing=True` on a flow"):
                await mowa.run(agent, "go", ref)
            assert not model._calls
            assert (await Mowa(client, HANDOFF, trace_content=True).run(agent, "go", ref)).result
        finally:
            reset_tracing_enabled(token)


async def test_c10_a_model_that_turns_out_to_take_no_tools(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        no = RuntimeError("this model does not support tools")
        agent, model = agent_of(no, "Action: mowa_propose\nAction Input: {}", "done")
        with pytest.raises(ValueError, match="native tool calling"):
            await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert len(model._calls) == 1 and host.sent("mowa_propose") == 0


async def test_a_crews_checkpoints_do_not_reach_the_run(host: Host, tmp_path: Path) -> None:
    async with host.client() as client:
        ref = await start(client)
        agent, _ = agent_of([propose(ref, "NOTE")], "done")
        from crewai.state.checkpoint_config import CheckpointConfig

        places = tmp_path / "checkpoints"
        task = Task(description="x", expected_output="y", agent=agent)
        crew = Crew(
            agents=[agent],
            tasks=[task],
            checkpoint=CheckpointConfig(location=str(places), on_events=["*"]),
        )
        agent.crew = crew
        await Mowa(client, HANDOFF).run(agent, "go", ref)
        crewai_event_bus.flush()
        assert not places.exists() and crew.checkpoint


# --- what is kept, printed and sent (C9) ---


@pytest.mark.parametrize("console", [False, True])
async def test_c9_nothing_private_is_kept_or_printed(
    remote: Remote, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, console: bool
) -> None:
    from crewai.events.event_listener import event_listener

    # One setting for the whole process, which every new `Crew` changes. Without it, nothing is ever printed.
    monkeypatch.setattr(event_listener.formatter, "verbose", True)
    host = remote.host
    host.set_facts({**PASS, "planted": "planted-fact"})
    seen: list[str] = []
    full: list[Result] = []

    async with remote.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF, on_result=lambda _, r: full.append(r), console=console)
        agent, model = agent_of(
            [propose(ref, payloadJson=json.dumps({"note": SECRET}))],
            [use("mowa_get_case", "g", {"caseId": ref["caseId"]})],
            "done",
            verbose=True,
        )

        def note(_: Any, event: Any) -> None:
            seen.append(event.model_dump_json(fallback=str))

        for kind in (ToolUsageStartedEvent, ToolUsageFinishedEvent):
            crewai_event_bus.on(kind)(note)
        try:
            outcome = await mowa.run(agent, "go", ref)
            host.act(ref["caseId"], "APPROVE_CALL")
            outcome = await again(mowa, agent, outcome)
            assert outcome.paused
            effect = outcome.paused["effects"][0]["effectId"]
            host.person("confirm", effect)
            outcome = await again(mowa, agent, outcome)
            crewai_event_bus.flush()
        finally:
            for kind in (ToolUsageStartedEvent, ToolUsageFinishedEvent):
                crewai_event_bus.off(kind, note)
        assert outcome.result and len(seen) == 4

        # The full result really has these, and only `on_result` got it.
        assert effect in repr([getattr(r, "data", None) for r in full])
        printed = capfd.readouterr().out
        kept = (
            json.dumps([outcome.history, outcome.reference, model._calls]) + repr(outcome.result) + repr(seen)
        )
        for private in ("agent-token", "planted-fact", "allowlist", "planted-effect", effect):
            assert private not in kept and private not in printed
        assert SECRET in kept and SECRET in repr(seen)
        assert "mowa_propose" in printed if console else not printed


async def test_c9_the_first_run_at_a_terminal_is_not_traced(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CrewAI would keep the run and offer to send it."""
    from crewai.events.listeners.tracing import utils

    monkeypatch.delenv("CREWAI_TRACING_ENABLED")
    monkeypatch.setattr(utils, "_is_test_environment", lambda: False)
    monkeypatch.setattr(utils, "_is_interactive_terminal", lambda: True)
    monkeypatch.setattr(utils, "is_first_execution", lambda: True)
    assert utils.should_auto_collect_first_time_traces()
    seen: list[Any] = []
    from crewai.telemetry.tracing.context import get_trace_session

    def look(_: Any) -> Any:
        seen.append(get_trace_session())
        return "done"

    async with host.client() as client:
        ref = await start(client)
        agent, _ = agent_of(look)
        assert (await Mowa(client, HANDOFF).run(agent, "go", ref)).result and seen == [None]
    assert not utils.should_suppress_tracing_messages()


# --- the README ---


async def test_the_readme_quickstart_runs(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(PACKAGE.parent.parent / ".bin"), prepend=os.pathsep)
    host.db = tmp_path / "case.db"
    text = (PACKAGE.parents[4] / "python/crewai/README.md").read_text()
    code: dict[str, Any] = {"__name__": "quickstart"}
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

    def first(messages: list[Message]) -> Any:
        assert "a drafted question" in str(messages)
        return [use("mowa_list_actions", "l", {"caseId": case["caseId"]})]

    model = Scripted.of("a drafted question", first, newest(MOVE), "done")
    assert await code["main"](model, lambda: acted.append(1)) == "done" and acted == [1]
