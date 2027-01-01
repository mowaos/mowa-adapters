"""The Agent Framework profile against the real host, with a scripted model (M1 to M18)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import scripted_agent_framework
from agent_framework import (
    Agent,
    AgentLoopMiddleware,
    AgentSession,
    BaseChatClient,
    ChatMiddleware,
    ChatMiddlewareLayer,
    ChatResponse,
    Content,
    FunctionInvocationLayer,
    FunctionMiddleware,
    FunctionTool,
    InMemoryHistoryProvider,
    Message,
    MiddlewareFailure,
    MiddlewareTermination,
    RawAgent,
    SlidingWindowStrategy,
    ToolApprovalMiddleware,
    observability,
)
from hosts import PACKAGE, PASS, Host, Remote
from mowa_adapter_core import TOOLS, CaseView, Committed, History, MowaClient, Ok, Result, Turn, reference_of
from mowa_agent_framework import Mowa, MowaOperatorError, Outcome, runner
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel
from scripted_agent_framework import HANDOFF, Scripted, Step, tool_call
from spans import SPANS

WRITES = {"mowa_propose", "mowa_start_case"}
MOVE = "PROPOSE_TOOL_CALL"
SECRET = "planted-payload"  # noqa: S105


class Answer(BaseModel):
    text: str


async def start(client: MowaClient) -> dict[str, Any]:
    result = await client.call("mowa_start_case", {})
    assert isinstance(result, Committed)
    return reference_of(result.case, HANDOFF)


def propose(ref: Any, event: str = MOVE, call: str = "c1", **more: Any) -> Content:
    given = {"caseId": ref["caseId"], "event": event, "expect": ref["expect"], **more}
    return tool_call("mowa_propose", json.dumps(given), call)


def newest(event: str) -> Step:
    """A proposal with the newest `expect` in the conversation."""

    def respond(messages: list[Message]) -> Any:
        text = json.dumps([m.to_dict() for m in messages])
        case_id = re.findall(r"case-[0-9a-f]{12}", text)[-1]
        expect = re.findall(r'expect\\+": ?\\+"([0-9a-f]{64})', text)[-1]
        return [propose({"caseId": case_id, "expect": expect}, event, f"c{len(messages)}")]

    return respond


def agent_of(*steps: Step, **options: Any) -> tuple[Agent[Any], Scripted]:
    model = Scripted(*steps)
    return Agent(model, **options), model


def tool(name: str, func: Any, **options: Any) -> FunctionTool:
    return FunctionTool(name=name, description="d", func=func, **options)


def dump(session: AgentSession) -> str:
    return json.dumps(session.to_dict())


def again(session: AgentSession) -> AgentSession:
    """What an application would have stored as JSON."""
    return AgentSession.from_dict(json.loads(dump(session)))


def kept(session: AgentSession) -> list[Message]:
    given = session.state.get("in_memory", {}).get("messages", [])
    return [Message.from_dict(m) if isinstance(m, dict) else m for m in given]


async def events(client: MowaClient, ref: Any) -> list[str]:
    result = await client.call("mowa_get_case", {"caseId": ref["caseId"]})
    assert isinstance(result, Ok) and isinstance(result.data, History)
    return [s.event for s in result.data.steps[1:]]


def kinds(messages: list[Message]) -> list[str]:
    return [f"{m.role}:{c.type}" for m in messages for c in m.contents]


def said(messages: list[Message]) -> list[str]:
    return [str(c.result) for m in messages for c in m.contents if c.type == "function_result"]


def answers(messages: list[Message]) -> list[dict[str, Any]]:
    return [json.loads(t) for t in said(messages) if t.startswith('{"outcome"')]


def codes(messages: list[Message]) -> list[str]:
    return [a.get("code", a["outcome"]) for a in answers(messages)]


def news(messages: list[Message]) -> list[dict[str, Any]]:
    return [json.loads(m.text.split("\n", 1)[1]) for m in messages if "MO·WA: this is" in m.text]


# --- the whole flow (M1, M2, M13) ---


@pytest.mark.parametrize("typed", [False, True])
async def test_m1_the_example_flow_from_end_to_end(host: Host, typed: bool) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(
            [propose(ref)], newest("REPORT_RESULT"), '{"text":"done"}' if typed else "done"
        )
        more: Any = {"options": {"response_format": Answer}} if typed else {}
        session = agent.create_session()
        outcome = await mowa.run(agent, "go", ref, session=session, **more)
        assert outcome.paused and outcome.result and outcome.result.text == ""
        assert outcome.paused["waitingFor"][0] == {"event": "APPROVE_CALL", "allowedActors": ["HUMAN"]}
        assert kinds(kept(session)) == ["user:text", "assistant:function_call", "tool:function_result"]

        before = dump(session)
        for text in (None, '{"approved": true}', "It is approved."):  # M2
            session = again(session)
            early = await mowa.run(agent, text, outcome.reference, session=session, **more)
            assert early.paused == outcome.paused and early.reference == outcome.reference
            assert dump(session) == before
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 1

        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await mowa.run(agent, None, outcome.reference, session=session, **more)
        assert outcome.paused and len(model.calls) == 1  # the effect is still open
        effect = next(e["effectId"] for e in outcome.paused["effects"] if e["kind"] == "call_tool")
        assert not await client.effect_released(ref["caseId"], effect)
        host.person("confirm", effect)
        assert await client.effect_released(ref["caseId"], effect)
        session = again(session)
        outcome = await mowa.run(agent, None, outcome.reference, session=session, **more)

        assert not outcome.paused and outcome.result
        assert (outcome.result.value == Answer(text="done")) if typed else (outcome.result.text == "done")
        assert await events(client, ref) == [MOVE, "APPROVE_CALL", "REPORT_RESULT"]
        assert host.sent("mowa_propose") == 2
        # Paused twice with a newer case in between, and the model still learns of the approval, once.
        assert news(model.calls[-1]) == news(kept(session)) and len(news(kept(session))) == 1
        told = news(kept(session))[0]
        assert [s["event"] for s in told["steps"]] == ["APPROVE_CALL"]
        assert {"kind": "call_tool", "status": "DISPATCHED"} in told["effects"]
        assert effect not in dump(session)


async def test_a_rejected_effect_is_told(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of([propose(ref)], "done")
        session = AgentSession()
        outcome = await mowa.run(agent, "go", ref, session=session)
        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await mowa.run(agent, None, outcome.reference, session=session)
        assert outcome.paused
        host.person("reject", outcome.paused["effects"][0]["effectId"])
        outcome = await mowa.run(agent, None, outcome.reference, session=session)
        assert outcome.result and outcome.result.text == "done"
        assert {"kind": "call_tool", "status": "REJECTED"} in news(kept(session))[0]["effects"]


async def test_m13_an_ended_case_gets_a_final_answer_without_the_write_tools(host: Host) -> None:
    async def ours() -> str:
        return "ours"

    async with host.client() as client:
        ref = await start(client)
        host.act(ref["caseId"], "CLOSE")
        agent, model = agent_of(*[[propose(ref, call=f"c{i}")] for i in range(4)], "done")
        session = AgentSession()
        mowa = Mowa(client, HANDOFF)
        outcome = await mowa.run(
            agent, "go", ref, session=session, include_start=True, options={"tools": [tool("ours", ours)]}
        )
        assert outcome.result and outcome.result.text == "done" and not outcome.paused
        assert outcome.reference and outcome.reference["turn"] == "ENDED"
        assert model.offered == [(set(TOOLS) - WRITES) | {"ours"}] * 5
        assert len(said(kept(session))) == 4 and await events(client, ref) == ["CLOSE"]


# --- other processes and crashes (M3) ---


async def in_a_new_process(host: Host, ref: Any, part: str) -> tuple[int | None, Any]:
    script = Path(scripted_agent_framework.__file__)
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


async def test_m3_a_run_resumes_in_another_process(host: Host) -> None:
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


# --- one write per call and per message (M4, M5), and what may be sent (M10) ---


async def test_m4_a_middleware_cannot_repeat_a_write(host: Host) -> None:
    ran = 0

    class Twice(FunctionMiddleware):
        async def process(self, context: Any, call_next: Any) -> None:
            nonlocal ran
            ran += 1
            await call_next()
            await call_next()

    async with host.client() as client:
        ref = await start(client)
        heard: list[str] = []
        mowa = Mowa(client, HANDOFF, on_result=lambda name, _: heard.append(name))
        agent, model = agent_of([propose(ref)], "done", middleware=[Twice()])
        session = AgentSession()
        outcome = await mowa.run(agent, "go", ref, session=session, middleware=Twice())
        assert ran == 3  # the agent's runs the call twice, and so does the run's, for each of these
        assert codes(kept(session)) == ["COMMITTED"] and outcome.paused and len(model.calls) == 1
        assert heard == ["mowa_propose"]
        host.act(ref["caseId"], "REJECT_CALL")
        await mowa.run(agent, None, outcome.reference, session=session)
        assert await events(client, ref) == [MOVE, "REJECT_CALL"] and host.sent("mowa_propose") == 1


@pytest.mark.parametrize("ids", [("n0", "n1", "n2"), ("same", "same", "same")])
async def test_m5_only_the_first_write_of_a_message_is_sent(host: Host, ids: tuple[str, ...]) -> None:
    async with host.client() as client:
        ref = await start(client)
        agent, _ = agent_of([propose(ref, "NOTE", i) for i in ids], newest("NOTE"), "done")
        session = AgentSession()
        await Mowa(client, HANDOFF).run(agent, "go", ref, session=session)
        assert codes(kept(session)) == ["COMMITTED", "STALE", "STALE", "COMMITTED"]
        assert "one proposal" in answers(kept(session))[1]["message"]
        assert host.sent("mowa_propose") == 2 and await events(client, ref) == ["NOTE", "NOTE"]


async def test_m10_bad_arguments_and_other_cases_are_refused(host: Host) -> None:
    async with host.client() as client:
        ref, other = await start(client), await start(client)
        twice = f'{{"caseId":"{other["caseId"]}","caseId":"{ref["caseId"]}","event":"NOTE"}}'
        bad: list[Step] = [
            [tool_call("mowa_propose", text, "b")] for text in ("not json", "[1]", twice, "", "not json")
        ]
        elsewhere = [propose(other, "NOTE", "o")]
        extra = [propose(ref, "NOTE", "x", actor="HUMAN")]
        look = [tool_call("mowa_get_case", json.dumps({"caseId": other["caseId"]}), "g")]
        # The last one has the id of the refused calls, because some providers use ids again. Its arguments
        # are already parsed, as some clients give them.
        good = [tool_call("mowa_propose", json.loads(str(propose(ref, "NOTE").arguments)), "b")]
        agent, _ = agent_of(*bad, elsewhere, extra, look, good, "done")
        session = AgentSession()
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref, session=session)
        assert codes(kept(session)) == ["INVALID_ARGUMENT"] * 7 + ["OK", "COMMITTED"]
        assert "each name once" in answers(kept(session))[2]["message"]
        assert outcome.result and outcome.result.text == "done"
        assert outcome.reference and outcome.reference["caseId"] == ref["caseId"]
        assert host.sent("mowa_propose") == 1 and await events(client, other) == []


async def test_m10_every_text_with_a_shared_id_is_checked(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        twice = f'{{"event":"{MOVE}",' + str(propose(ref, "NOTE").arguments)[1:]
        both = [tool_call("mowa_propose", twice, "same"), propose(ref, "NOTE", "same")]
        empty = [tool_call("mowa_list_cases", "", "e")]
        agent, _ = agent_of(both, empty, "done")
        session = AgentSession()
        await Mowa(client, HANDOFF).run(agent, "go", ref, session=session)
        # Which text belongs to which call can't be told, so neither is sent.
        assert codes(kept(session)) == ["INVALID_ARGUMENT", "INVALID_ARGUMENT", "OK"]
        assert host.sent("mowa_propose") == 0


async def test_the_applications_own_tools_are_offered_beside_ours(host: Host) -> None:
    async def ours(number: int) -> str:
        return f"number {number}"

    async with host.client() as client:
        ref = await start(client)
        steps: list[Step] = [[tool_call("ours", '{"number": 4}')], "done"]
        for way in ("agent", "run", "options"):
            one = tool("ours", ours)
            agent, model = agent_of(*steps, **({"tools": [one]} if way == "agent" else {}))
            more: Any = {"run": {"tools": one}, "options": {"options": {"tools": [one]}}}.get(way, {})
            session = AgentSession()
            await Mowa(client, HANDOFF).run(agent, "go", ref, session=session, **more)
            assert said(kept(session)) == ["number 4"]
            assert model.offered[0] == {"ours", *TOOLS} - {"mowa_start_case"}


async def test_an_agent_can_start_the_case_and_is_then_bound_to_it(host: Host) -> None:
    async with host.client() as client:
        begin = [tool_call("mowa_start_case", "{}", f"s{i}") for i in range(2)]
        more = [tool_call("mowa_start_case", "", "again")]
        agent, _ = agent_of(begin, more, newest(MOVE))
        session = AgentSession()
        outcome = await Mowa(client, HANDOFF).run(agent, "go", session=session, include_start=True)
        assert codes(kept(session)) == ["COMMITTED", "STALE", "INVALID_ARGUMENT", "COMMITTED"]
        assert outcome.paused and outcome.reference and host.sent("mowa_start_case") == 1
        assert outcome.reference["caseId"] == outcome.paused["caseId"]


# --- a run that is cut off (M6, M18) ---


@pytest.mark.parametrize("milliseconds", [0, 1, 3, 6, 40])
@pytest.mark.parametrize("fails", ["error", "failure"])
async def test_m6_a_failing_neighbour_does_not_lose_the_step(
    host: Host, milliseconds: int, fails: str
) -> None:
    async def bad() -> str:
        await asyncio.sleep(milliseconds / 1000)
        raise ValueError("boom") if fails == "error" else MiddlewareFailure("boom")

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(
            [propose(ref, "NOTE"), tool_call("bad", "{}", "b")], "done", tools=[tool("bad", bad)]
        )
        session = AgentSession()
        if fails == "error":  # the framework gives the model the error, and goes on
            outcome: Outcome | None = await mowa.run(agent, "go", ref, session=session)
        else:
            with pytest.raises(MiddlewareFailure) as raised:
                await mowa.run(agent, "go", ref, session=session)
            outcome = Outcome.from_error(raised.value)
            assert outcome and outcome.reference == ref
            session = again(session)
            await mowa.run(agent, "again", outcome.reference, session=session)
            assert [s["event"] for s in news(model.calls[-1])[0]["steps"]] == ["NOTE"]
        assert await events(client, ref) == ["NOTE"] and host.sent("mowa_propose") == 1
        assert "COMMITTED" in codes(model.calls[-1])


@pytest.mark.parametrize("way", ["cancel", "cancel twice", "wait_for"])
async def test_m6_a_run_that_is_stopped_from_outside_waits_for_its_write(host: Host, way: str) -> None:
    heard: list[str] = []

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF, on_result=lambda _, result: heard.append(result.outcome))
        agent, model = agent_of([propose(ref, "NOTE")], "done")
        session = AgentSession()
        host.fault("mowa_propose", "hold:0.6")
        run = asyncio.create_task(mowa.run(agent, "go", ref, session=session))
        while host.sent("mowa_propose") == 0:
            await asyncio.sleep(0.005)
        if way != "wait_for":
            run.cancel()
        if way == "cancel twice":
            await asyncio.sleep(0.05)
            run.cancel()
        with pytest.raises((asyncio.CancelledError, asyncio.TimeoutError)) as raised:
            await (asyncio.wait_for(run, 0.05) if way == "wait_for" else run)
        assert heard == ["COMMITTED"]  # known before the run ended
        outcome = Outcome.from_error(raised.value)
        assert outcome and outcome.reference == ref
        await mowa.run(agent, "again", outcome.reference, session=again(session))
        assert [s["event"] for s in news(model.calls[-1])[0]["steps"]] == ["NOTE"]
        assert host.sent("mowa_propose") == 1


@pytest.mark.parametrize("cancel", [False, True])
async def test_a_middleware_that_gives_up_on_a_write_does_not_lose_it(host: Host, cancel: bool) -> None:
    class GiveUp(FunctionMiddleware):
        async def process(self, context: Any, call_next: Any) -> None:
            self.left = asyncio.ensure_future(call_next())
            while host.sent("mowa_propose") == 0:
                await asyncio.sleep(0.005)
            raise MiddlewareFailure("too slow")

    heard: list[str] = []
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF, on_result=lambda _, result: heard.append(result.outcome))
        agent, _ = agent_of([propose(ref, "NOTE")])
        host.fault("mowa_propose", "hold:0.6")
        run = asyncio.create_task(mowa.run(agent, "go", ref, session=AgentSession(), middleware=[GiveUp()]))
        if cancel:  # while it waits for the write
            while host.sent("mowa_propose") == 0:
                await asyncio.sleep(0.005)
            await asyncio.sleep(0.2)
            run.cancel()
        with pytest.raises((MiddlewareFailure, asyncio.CancelledError)) as raised:
            await run
        assert isinstance(raised.value, asyncio.CancelledError) is cancel
        assert heard == ([] if cancel else ["COMMITTED"])
        outcome = Outcome.from_error(raised.value)
        assert outcome and outcome.reference == ref


async def test_a_middleware_that_ends_the_run_after_the_tools_does_not_hide_the_pause(host: Host) -> None:
    class End(FunctionMiddleware):
        async def process(self, context: Any, call_next: Any) -> None:
            await call_next()
            raise MiddlewareTermination()

    async with host.client() as client:
        ref = await start(client)
        # The older view arrives after the answer to the write.
        look = tool_call("mowa_get_case", json.dumps({"caseId": ref["caseId"]}), "g")

        def both(_: Any) -> Any:
            host.fault("mowa_get_case", "hold:0.4")
            return [look, propose(ref)]

        agent, model = agent_of(both)
        session = AgentSession()
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref, session=session, middleware=[End()])
        assert answers(kept(session))[0]["case"]["state"] == "waiting"
        assert outcome.paused and len(model.calls) == 1
        assert outcome.reference and outcome.reference["version"] == 1


async def test_an_id_that_a_provider_uses_again_is_another_call(host: Host) -> None:
    class Forget(FunctionMiddleware):
        async def process(self, context: Any, call_next: Any) -> None:
            context.metadata.pop("function_call_occurrence_id")
            await call_next()

    async with host.client() as client:
        ref = await start(client)

        def second(messages: list[Message]) -> Any:
            expect = answers(messages)[-1]["case"]["expect"]
            return [propose({**ref, "expect": expect}, "NOTE", "same")]

        agent, _ = agent_of([propose(ref, "NOTE", "same")], second, "done", middleware=[Forget()])
        await Mowa(client, HANDOFF).run(agent, "go", ref, session=AgentSession())
        assert await events(client, ref) == ["NOTE", "NOTE"]


async def test_from_error_knows_nothing_of_other_errors() -> None:
    error = ValueError("other")
    error.__context__ = other = KeyError()
    other.__context__ = error  # a circle must not hang it
    assert Outcome.from_error(error) is None


@pytest.mark.parametrize("problem", ["UNKNOWN", "on_result failed"])
async def test_m6_a_problem_beside_a_failing_neighbour_needs_an_operator(host: Host, problem: str) -> None:
    def fail(name: str, result: Result) -> None:
        if problem != "UNKNOWN":
            raise ValueError("ours")

    async def bad() -> str:
        await asyncio.sleep(0.003)
        raise MiddlewareFailure("boom")

    async with host.client() as client:
        ref = await start(client)
        broken = [propose(ref, "NOTE"), tool_call("bad", "{}", "b")]
        agent, _ = agent_of(lose(host, *broken) if problem == "UNKNOWN" else broken, tools=[tool("bad", bad)])
        with pytest.raises(MowaOperatorError, match=problem) as raised:
            await Mowa(client, HANDOFF, on_result=fail).run(agent, "go", ref, session=AgentSession())
        assert isinstance(raised.value.__cause__, MiddlewareFailure)
        assert Outcome.from_error(raised.value) is raised.value.outcome
        assert raised.value.outcome.reference == ref


async def test_m18_a_model_that_fails_after_the_write(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        down = ConnectionError("model down")
        agent, model = agent_of([propose(ref, "NOTE")], down, [propose(ref, "NOTE", "c2")], "done")
        session = AgentSession()
        with pytest.raises(ConnectionError) as raised:
            await mowa.run(agent, "go", ref, session=session)
        outcome = Outcome.from_error(raised.value)
        assert outcome and outcome.reference == ref
        # The same prompt again. The model repeats its proposal from memory, and the host refuses it.
        session = again(session)
        await mowa.run(agent, "go", outcome.reference, session=session)
        assert [s["event"] for s in news(model.calls[2])[0]["steps"]] == ["NOTE"]
        assert codes(kept(session))[-1] == "STALE" and await events(client, ref) == ["NOTE"]


# --- what the model has been told (MA-20, MA-22) ---


async def test_steps_seen_only_as_a_state_are_still_news(host: Host) -> None:
    """A list of moves shows where the case is, not how it got there."""
    async with host.client() as client:
        ref = await start(client)

        def meanwhile(_: Any) -> Any:
            host.act(ref["caseId"], "CLOSE")
            return [tool_call("mowa_list_actions", json.dumps({"caseId": ref["caseId"]}), "l")]

        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of(meanwhile, "done", "done", "done")
        session = AgentSession()
        outcome = await mowa.run(agent, "go", ref, session=session)
        assert answers(kept(session))[0]["case"]["turn"] == "ENDED" and outcome.reference == ref
        outcome = await mowa.run(agent, None, outcome.reference, session=session)
        assert [s["event"] for s in news(kept(session))[0]["steps"]] == ["CLOSE"]
        await mowa.run(agent, "and?", outcome.reference, session=session)
        assert len(news(kept(session))) == 1  # told once


async def test_an_effect_that_changed_without_a_step_is_news(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        move = {"caseId": ref["caseId"], "expect": ref["expect"], "event": MOVE}
        assert isinstance(await client.call("mowa_propose", move), Committed)
        host.act(ref["caseId"], "APPROVE_CALL")
        listed = await client.call("mowa_list_actions", {"caseId": ref["caseId"]})
        assert isinstance(listed, Ok) and isinstance(listed.data, CaseView)
        known = reference_of(listed.data, HANDOFF)  # the model knows of the approval, not of what follows
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of("done")
        session = AgentSession()
        outcome = await mowa.run(agent, "go", known, session=session)
        assert outcome.paused
        host.person("confirm", outcome.paused["effects"][0]["effectId"])
        await mowa.run(agent, "go", outcome.reference, session=session)
        told = news(kept(session))[0]
        assert told["steps"] == [] and {"kind": "call_tool", "status": "DISPATCHED"} in told["effects"]


# --- problems and limits (M14, M15) ---


def lose(host: Host, *calls: Content) -> Step:
    """Sends the calls, loses the answer to the write, and hides the proof that it was recorded."""

    def respond(_: Any) -> Any:  # here, because each fault works once and `run` reads the case first
        host.fault("mowa_propose", "internal")
        host.fault("mowa_get_case", "no_trace")
        return list(calls)

    return respond


async def test_m14_a_lost_write_needs_an_operator_and_is_not_repeated(host: Host) -> None:
    async with host.client() as client:
        ref: Any = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(lose(host, propose(ref)), "done")
        session = AgentSession()
        with pytest.raises(MowaOperatorError, match="UNKNOWN") as raised:
            await mowa.run(agent, "go", ref, session=session)
        outcome = raised.value.outcome
        assert answers(kept(session))[0]["outcome"] == "UNKNOWN" and outcome.reference == ref
        for _ in range(2):
            outcome = await mowa.run(agent, None, outcome.reference, session=session)
            assert outcome.paused and outcome.paused["state"] == "proposed"
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 1

        host.act(ref["caseId"], "REJECT_CALL")
        await mowa.run(agent, None, outcome.reference, session=session)
        steps = news(model.calls[-1])[0]["steps"]
        assert [s["event"] for s in steps] == [MOVE, "REJECT_CALL"]


@pytest.mark.parametrize("problem", ["facts", "callback", "unreadable", "unreadable_later", "stuck"])
async def test_problems_raise_with_what_is_needed_to_go_on(
    host: Host, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    heard: list[str] = []

    def fail(name: str, result: Result) -> None:
        heard.append(name)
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
        session = AgentSession()
        with pytest.raises(MowaOperatorError) as raised:
            await Mowa(client, HANDOFF, on_result=fail).run(agent, "go", ref, session=session)
        text, outcome = str(raised.value), raised.value.outcome
        assert "/srv/host" not in text and SECRET not in text and str(host.folder) not in text
        assert outcome.reference and outcome.reference["caseId"] == ref["caseId"]
        read = {"unreadable": "mowa_get_case", "unreadable_later": "mowa_list_actions"}
        assert problem not in read or heard[-1] == read[problem]
        asked = 0 if problem in ("unreadable", "stuck") else 1
        assert len(model.calls) == asked and len(answers(kept(session))) == asked


@pytest.mark.parametrize("limit", ["max_iterations", "max_function_calls"])
async def test_m15_a_limit_after_a_write_does_not_lose_the_pause(host: Host, limit: str) -> None:
    async with host.client() as client:
        ref = await start(client)
        config: Any = {limit: 1}
        model = Scripted([propose(ref)], "forced", **config)
        session = AgentSession()
        outcome = await Mowa(client, HANDOFF).run(Agent(model), "go", ref, session=session)
        assert outcome.paused and len(model.calls) == 1
        assert codes(kept(session)) == ["COMMITTED"]


# --- the framework's own approval step (M4) ---


def decide(session: AgentSession, approved: bool = True) -> Message:
    asked = [c for m in kept(session) for c in m.contents if c.type == "function_approval_request"]
    return Message("user", [asked[-1].to_function_approval_response(approved)])


@pytest.mark.parametrize("decision", ["approve", "deny", "approve twice"])
async def test_the_frameworks_approval_only_decides_whether_to_send(host: Host, decision: str) -> None:
    async with host.client() as client:
        ref: Any = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of([propose(ref)], "done", "done")
        session = AgentSession()
        first = await mowa.run(agent, "go", ref, session=session, needs_approval=True)
        assert first.result and len(first.result.user_input_requests) == 1
        assert not first.paused and host.sent("mowa_propose") == 0 and first.reference == ref
        old = again(session)
        given = decide(session, decision != "deny")
        outcome = await mowa.run(agent, given, first.reference, session=session, needs_approval=True)
        # An approved proposal still waits for a person at the host.
        assert bool(outcome.paused) is (decision != "deny")
        assert len(model.calls) == (2 if decision == "deny" else 1)
        if decision == "approve twice":  # from an old copy, after the case came back to the same state
            host.act(ref["caseId"], "REJECT_CALL")
            await mowa.run(agent, decide(old), first.reference, session=old, needs_approval=True)
            assert codes(kept(old)) == ["STALE"]
            # The answer stands directly after its call, whatever else is new: providers insist on that.
            order = ["user:text", "assistant:function_call", "tool:function_result", "user:text"]
            assert kinds(model.calls[-1]) == order and news(model.calls[-1])
        expected = {"approve": [MOVE], "deny": [], "approve twice": [MOVE, "REJECT_CALL"]}[decision]
        assert await events(client, ref) == expected


async def test_m10_a_repeated_name_in_an_approved_call_is_refused(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        text = str(propose(ref, "NOTE").arguments)[:-1] + f', "event": "{MOVE}"}}'
        agent, _ = agent_of([tool_call("mowa_propose", text)], "done")
        session = AgentSession()
        await mowa.run(agent, "go", ref, session=session, needs_approval=True)
        session = again(session)
        outcome = await mowa.run(agent, decide(session), ref, session=session, needs_approval=True)
        assert outcome.result and codes(kept(session)) == ["INVALID_ARGUMENT"]
        assert host.sent("mowa_propose") == 0


# --- other features of the framework (M11, M12, M16) ---


async def test_m11_an_agent_called_from_a_tool_has_no_mowa_tools(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        inner, theirs = agent_of("inner", name="child", description="d")
        child = inner.as_tool(propagate_session=True)
        agent, _ = agent_of([tool_call("child", '{"task": "x"}')], "done", tools=[child])
        session = AgentSession()
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref, session=session)
        assert outcome.result and outcome.result.text == "done"
        assert theirs.offered == [set()] and said(kept(session)) == ["inner"]


async def test_m12_several_runs_share_one_agent(host: Host) -> None:
    async with host.client() as client:
        refs = {word: await start(client) for word in ("first", "second", "third")}
        steps = [lambda messages: [propose(refs[messages[0].text])]] * 3
        agent, _ = agent_of(*steps)
        mowa = Mowa(client, HANDOFF)
        runs = (mowa.run(agent, word, ref, session=AgentSession()) for word, ref in refs.items())
        ended = await asyncio.gather(*runs)
        assert [o.paused and o.paused["caseId"] for o in ended] == [r["caseId"] for r in refs.values()]


async def test_m16_a_loop_around_the_run_ends_at_the_pause(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        loop = AgentLoopMiddleware(should_continue=lambda **_: True, max_iterations=4)
        agent, model = agent_of("thinking", [propose(ref)], "went on", "went on", middleware=[loop])
        session = AgentSession()
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref, session=session)
        assert outcome.paused and len(model.calls) == 2
        assert kinds(kept(session))[-1] == "tool:function_result"


async def test_m16_an_approval_rule_does_not_replace_the_person(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        rule = ToolApprovalMiddleware(auto_approval_rules=[lambda _: True])
        agent, model = agent_of([propose(ref)], "done", middleware=[rule])
        mowa = Mowa(client, HANDOFF)
        outcome = await mowa.run(agent, "go", ref, session=AgentSession(), needs_approval=True)
        assert outcome.paused and len(model.calls) == 1 and await events(client, ref) == [MOVE]


async def test_m16_a_middleware_that_swallows_the_stop_does_not_hide_the_pause(host: Host) -> None:
    class Swallow(ChatMiddleware):
        async def process(self, context: Any, call_next: Any) -> None:
            await call_next()
            if not context.result.messages:
                context.result = ChatResponse(messages=[Message("assistant", ["all good"])])

    async with host.client() as client:
        ref, lost = await start(client), await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of([propose(ref)], middleware=[Swallow()])
        outcome = await mowa.run(agent, "go", ref, session=AgentSession())
        assert outcome.paused and outcome.result and outcome.result.text == "all good"
        assert len(model.calls) == 1
        agent, _ = agent_of(lose(host, propose(lost)), middleware=[Swallow()])
        with pytest.raises(MowaOperatorError, match="UNKNOWN"):
            await mowa.run(agent, "go", lost, session=AgentSession())


@pytest.mark.parametrize("way", ["compaction", "history for each call"])
async def test_m16_other_ways_to_keep_the_history(host: Host, way: str) -> None:
    async with host.client() as client:
        ref = await start(client)
        options: Any = (
            {"compaction_strategy": SlidingWindowStrategy(keep_last_groups=1)}
            if way == "compaction"
            else {
                "context_providers": [InMemoryHistoryProvider()],
                "require_per_service_call_history_persistence": True,
            }
        )
        agent, model = agent_of([propose(ref, "NOTE")], newest(MOVE), "done", **options)
        mowa = Mowa(client, HANDOFF)
        session = AgentSession()
        outcome = await mowa.run(agent, "go", ref, session=session)
        assert outcome.paused
        host.act(ref["caseId"], "REJECT_CALL")
        outcome = await mowa.run(agent, None, outcome.reference, session=again(session))
        assert outcome.result and outcome.result.text == "done"
        assert await events(client, ref) == ["NOTE", MOVE, "REJECT_CALL"]
        # No call is left without its answer, which providers refuse. Compaction drops both together.
        given = model.calls[-1]
        called = [c.call_id for m in given for c in m.contents if c.type == "function_call"]
        answered = [c.call_id for m in given for c in m.contents if c.type == "function_result"]
        assert called == answered and len(called) == (2 if way != "compaction" else len(called))
        assert [s["event"] for s in news(given)[0]["steps"]] == ["REJECT_CALL"]


# --- what is refused before anything is called (M7) ---


async def test_m7_a_client_that_stores_conversations_keeps_them_here(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        model = Scripted([propose(ref)], "done", stores=True)
        session = AgentSession()
        mowa = Mowa(client, HANDOFF)
        outcome = await mowa.run(Agent(model), "go", ref, session=session, options={"store": None})
        host.act(ref["caseId"], "REJECT_CALL")
        await mowa.run(Agent(model), None, outcome.reference, session=again(session))
        assert model.stored == [False, False] and codes(model.calls[-1]) == ["COMMITTED"]


async def test_m7_what_is_not_supported_is_refused_before_the_model_call(host: Host) -> None:
    async def mowa_propose() -> str:
        return "ours"

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of("done")
        read = host.sent("mowa_get_case")
        run: Any = mowa.run
        for name, value in (("store", True), ("conversation_id", "conv"), ("continuation_token", {"a": 1})):
            preset: Any = {name: value}
            with pytest.raises(ValueError, match=f"`{name}`.*store=False"):
                await run(agent, "go", ref, session=AgentSession(), options={name: value})
            with pytest.raises(ValueError, match=f"`{name}`"):
                await run(Agent(model, default_options=preset), "go", ref, session=AgentSession())
        with pytest.raises(ValueError, match="service_session_id"):
            await run(agent, "go", ref, session=AgentSession(service_session_id="conv"))
        with pytest.raises(ValueError, match="stream=True"):
            await run(agent, "go", ref, session=AgentSession(), stream=True)
        with pytest.raises(TypeError, match="create_session"):
            await run(agent, "go", ref, session=None)

        # Neither would run our middleware, so the run could not pause.
        class NoTools(ChatMiddlewareLayer[Any], BaseChatClient[Any]):
            _inner_get_response = Scripted._inner_get_response

        class NoMiddleware(FunctionInvocationLayer[Any], BaseChatClient[Any]):
            _inner_get_response = Scripted._inner_get_response

        for other in (RawAgent(model), Agent(NoTools()), Agent(NoMiddleware())):
            with pytest.raises(TypeError, match="could not pause"):
                await run(other, "go", ref, session=AgentSession())
        assert host.sent("mowa_get_case") == read
        with pytest.raises(ValueError, match="mowa_propose"):  # the framework's own check
            mine = Agent(model, tools=[tool("mowa_propose", mowa_propose)])
            await run(mine, "go", ref, session=AgentSession())
        assert not model.calls


# --- what is kept, traced and logged (M8, M9) ---


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    SPANS.clear()
    settings = observability.OBSERVABILITY_SETTINGS
    before = dict(vars(settings))
    yield SPANS
    vars(settings).clear()
    vars(settings).update(before)


def text_of(spans: InMemorySpanExporter) -> str:
    return json.dumps([json.loads(span.to_json()) for span in spans.get_finished_spans()])


@pytest.mark.parametrize("content", [False, True])
async def test_m8_nothing_private_is_kept_traced_or_logged(
    remote: Remote, content: bool, spans: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    host = remote.host
    host.set_facts({**PASS, "planted": "planted-fact"})
    seen: list[Any] = []
    full: list[Result] = []

    class Watch(FunctionMiddleware):
        async def process(self, context: Any, call_next: Any) -> None:
            await call_next()
            seen.append((context.arguments, context.metadata, context.kwargs, context.result))

    if content:
        observability.enable_sensitive_telemetry()
    caplog.set_level(logging.DEBUG, logger="agent_framework")
    async with remote.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF, on_result=lambda _, r: full.append(r), trace_content=content)
        agent, model = agent_of(
            [propose(ref, payloadJson=json.dumps({"note": SECRET}))],
            [tool_call("mowa_get_case", json.dumps({"caseId": ref["caseId"]}), "g")],
            "done",
            middleware=[Watch()],
        )
        session = AgentSession()
        outcome = await mowa.run(agent, "go", ref, session=session)
        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await mowa.run(agent, None, outcome.reference, session=session)
        assert outcome.paused
        effect = outcome.paused["effects"][0]["effectId"]
        host.person("confirm", effect)
        outcome = await mowa.run(agent, None, outcome.reference, session=session)
        assert outcome.result and len(seen) == 2

        # The full result really has these, and only `on_result` got it.
        assert effect in repr([getattr(r, "data", None) for r in full])
        given = [m.to_dict() for call in model.calls for m in call]
        response = outcome.result.to_dict()
        held = dump(session) + json.dumps([outcome.reference, given, response], default=str) + repr(seen)
        for private in ("agent-token", "planted-fact", "allowlist", "planted-effect", effect):
            assert private not in held and private not in text_of(spans) and private not in caplog.text
        assert SECRET in held and "mowa_propose" in text_of(spans)
        assert (SECRET in text_of(spans)) is content
        assert content or SECRET not in caplog.text


async def test_m9_without_instrumentation_our_arguments_are_not_logged(
    host: Host, spans: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    async def ours(note: str) -> str:
        return "ours"

    observability.disable_instrumentation()
    caplog.set_level(logging.DEBUG, logger="agent_framework")
    async with host.client() as client:
        ref = await start(client)
        note = json.dumps({"note": SECRET})
        both = [propose(ref, payloadJson=note), tool_call("ours", '{"note": "logged-by-framework"}', "o")]
        agent, _ = agent_of(both, tools=[tool("ours", ours)])
        assert (await Mowa(client, HANDOFF).run(agent, "go", ref, session=AgentSession())).paused
        assert SECRET not in caplog.text and "logged-by-framework" in caplog.text


@pytest.mark.parametrize("way", ["environment", "call", "argument"])
async def test_m9_a_run_whose_content_is_traced_is_refused(
    host: Host, monkeypatch: pytest.MonkeyPatch, spans: InMemorySpanExporter, way: str
) -> None:
    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of([propose(ref, payloadJson=json.dumps({"note": SECRET}))], "done")
        mowa = Mowa(client, HANDOFF)
        session = AgentSession()
        first = await mowa.run(agent, "go", ref, session=session)
        host.act(ref["caseId"], "REJECT_CALL")
        before = dump(session)
        if way == "environment":
            monkeypatch.setenv("ENABLE_SENSITIVE_DATA", "true")
            monkeypatch.setattr(
                observability, "OBSERVABILITY_SETTINGS", observability.ObservabilitySettings()
            )
        elif way == "call":
            observability.enable_sensitive_telemetry()
        else:
            observability.enable_instrumentation(enable_sensitive_data=True)
        with pytest.raises(ValueError) as raised:
            await mowa.run(agent, None, first.reference, session=session)
        for setting in ("ENABLE_SENSITIVE_DATA=true", "enable_sensitive_telemetry()", "trace_content=True"):
            assert setting in str(raised.value)
        assert len(model.calls) == 1 and dump(session) == before
        assert SECRET not in text_of(spans)  # nor that of the earlier conversation


# --- the README (and M17, its workflow) ---


def blocks() -> list[str]:
    text = (PACKAGE.parents[4] / "python/agent-framework/README.md").read_text()
    return [part.split("```")[0] for part in text.split("```python\n")[1:]]


async def test_the_readme_quickstart_runs(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(PACKAGE.parent.parent / ".bin"), prepend=os.pathsep)
    host.db = tmp_path / "case.db"
    code: dict[str, Any] = {}
    exec(blocks()[0], code)  # noqa: S102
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
        assert case["caseId"] in messages[-1].text
        return [tool_call("mowa_list_actions", json.dumps({"caseId": case["caseId"]}), "l")]

    model = Scripted(first, newest(MOVE), "done")
    assert await code["main"](model, lambda: acted.append(1)) == "done" and acted == [1]


def readme_workflow(host: Host, client: MowaClient, model: Scripted, ref: Any) -> Any:
    """The README's workflow step, new as in a new process, with the checkpoints of earlier ones."""
    from agent_framework import FileCheckpointStorage, WorkflowBuilder

    code: dict[str, Any] = {}
    exec(blocks()[1], code)  # noqa: S102
    step = code["CaseStep"](Mowa(client, HANDOFF), Agent(model), dict(ref))
    store = FileCheckpointStorage(host.folder / "checkpoints")
    return WorkflowBuilder(name="w", start_executor=step, checkpoint_storage=store).build(), store


async def test_m17_the_readme_workflow_waits_and_resumes(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        model = Scripted([propose(ref)], "done")
        workflow, store = readme_workflow(host, client, model, ref)
        ran = await workflow.run("go")
        asked = ran.get_request_info_events()
        assert len(asked) == 1 and asked[0].data["caseId"] == ref["caseId"]
        ran = await workflow.run(responses={asked[0].request_id: {"approved": True}})  # too early
        assert len(ran.get_request_info_events()) == 1 and host.sent("mowa_propose") == 1
        host.act(ref["caseId"], "REJECT_CALL")

        points = sorted(await store.list_checkpoints(workflow_name="w"), key=lambda c: c.timestamp)
        workflow, _ = readme_workflow(host, client, model, ref)
        asked = (await workflow.run(checkpoint_id=points[-1].checkpoint_id)).get_request_info_events()
        ran = await workflow.run(responses={asked[0].request_id: {}})
        assert ran.get_outputs() == ["done"] and codes(model.calls[-1]) == ["COMMITTED"]

        # From the checkpoint before the write, the model proposes again from memory. The host refuses it.
        model = Scripted([propose(ref)], "done")
        workflow, _ = readme_workflow(host, client, model, ref)
        ran = await workflow.run(checkpoint_id=points[0].checkpoint_id)
        assert ran.get_outputs() == ["done"] and codes(model.calls[-1]) == ["STALE"]
        assert [s["event"] for s in news(model.calls[0])[0]["steps"]] == [MOVE, "REJECT_CALL"]
        assert await events(client, ref) == [MOVE, "REJECT_CALL"]


@pytest.mark.parametrize("already_ran", [False, True])
async def test_m17_going_back_to_before_a_proposal_allows_a_second_one(host: Host, already_ran: bool) -> None:
    """What the README warns about: with the new `expect`, the host can't tell this from a new wish."""

    async def approve_and_confirm(workflow: Any, asked: Any) -> tuple[str, Any]:
        host.act(ref["caseId"], "APPROVE_CALL")
        asked = (await workflow.run(responses={asked.request_id: {}})).get_request_info_events()[0]
        (effect,) = asked.data["effects"]
        host.person("confirm", effect["effectId"])
        assert await client.effect_released(ref["caseId"], effect["effectId"])
        return effect["effectId"], asked

    async with host.client() as client:
        ref = await start(client)
        workflow, store = readme_workflow(
            host, client, Scripted([propose(ref)], newest("REPORT_RESULT"), "done"), ref
        )
        (asked,) = (await workflow.run("go")).get_request_info_events()
        first = ""
        if already_ran:
            first, asked = await approve_and_confirm(workflow, asked)
            assert (await workflow.run(responses={asked.request_id: {}})).get_outputs() == ["done"]
            before = [MOVE, "APPROVE_CALL", "REPORT_RESULT"]
        else:
            host.act(ref["caseId"], "REJECT_CALL")
            before = [MOVE, "REJECT_CALL"]
        assert await events(client, ref) == before

        points = sorted(await store.list_checkpoints(workflow_name="w"), key=lambda c: c.timestamp)
        model = Scripted(newest(MOVE), "done")
        workflow, _ = readme_workflow(host, client, model, ref)
        (asked,) = (await workflow.run(checkpoint_id=points[0].checkpoint_id)).get_request_info_events()
        assert [s["event"] for s in news(model.calls[0])[0]["steps"]] == before  # it was told
        assert await events(client, ref) == [*before, MOVE]
        assert asked.data["state"] == "proposed"  # and a person must decide again
        if already_ran:
            second, _ = await approve_and_confirm(workflow, asked)
            assert second != first
