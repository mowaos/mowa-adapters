"""The Pydantic AI profile against the real host, with a scripted model (P1 to P17)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import scripted_pydantic
from hosts import PACKAGE, PASS, Host, Remote
from mowa_adapter_core import TOOLS, CaseView, Committed, History, MowaClient, Ok, Result, Turn, reference_of
from mowa_pydantic_ai import Mowa, MowaOperatorError, Outcome, runner
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel
from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    Tool,
    ToolApproved,
    ToolDenied,
    UsageLimitExceeded,
    UsageLimits,
    UserError,
)
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls, Instrumentation
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.instrumented import InstrumentationSettings
from scripted_pydantic import HANDOFF, Scripted, Step

WRITES = {"mowa_propose", "mowa_start_case"}
MOVE = "PROPOSE_TOOL_CALL"
SECRET = "planted-payload"  # noqa: S105


class Answer(BaseModel):
    text: str


def answer(text: str = "done") -> list[ToolCallPart]:
    return [ToolCallPart("final_result", {"text": text}, "out")]


async def start(client: MowaClient) -> dict[str, Any]:
    result = await client.call("mowa_start_case", {})
    assert isinstance(result, Committed)
    return reference_of(result.case, HANDOFF)


def propose(ref: Any, event: str = MOVE, call: str = "c1", **more: Any) -> ToolCallPart:
    given = {"caseId": ref["caseId"], "event": event, "expect": ref["expect"], **more}
    return ToolCallPart("mowa_propose", given, call)


def newest(event: str) -> Step:
    """A proposal with the newest `expect` in the conversation."""

    def respond(messages: list[ModelMessage]) -> Any:
        text = dump(messages)
        case_id = re.findall(r"case-[0-9a-f]{12}", text)[-1]
        expect = re.findall(r'expect\\+": ?\\+"([0-9a-f]{64})', text)[-1]
        return [propose({"caseId": case_id, "expect": expect}, event, f"c{len(messages)}")]

    return respond


def agent_of(*steps: Step, **options: Any) -> tuple[Agent[Any, Any], Scripted]:
    model = Scripted(*steps)
    return Agent(model.model, **options), model


def dump(messages: list[ModelMessage]) -> str:
    return ModelMessagesTypeAdapter.dump_json(messages).decode()


async def events(client: MowaClient, ref: Any) -> list[str]:
    result = await client.call("mowa_get_case", {"caseId": ref["caseId"]})
    assert isinstance(result, Ok) and isinstance(result.data, History)
    return [s.event for s in result.data.steps[1:]]


def kinds(messages: list[ModelMessage]) -> list[str]:
    return [p.part_kind for m in messages for p in m.parts]


def said(messages: list[ModelMessage], kind: str = "tool-return") -> list[Any]:
    return [getattr(p, "content", None) for m in messages for p in m.parts if p.part_kind == kind]


def answers(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    return [json.loads(t) for t in said(messages) if str(t).startswith('{"outcome"')]


def codes(messages: list[ModelMessage]) -> list[str]:
    return [a.get("code", a["outcome"]) for a in answers(messages)]


def news(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    texts = [str(t) for t in said(messages, "user-prompt")]
    return [json.loads(t.split("\n", 1)[1]) for t in texts if "MO·WA: this is" in t]


async def again(
    mowa: Mowa, agent: Agent[Any, Any], last: Outcome | None, prompt: Any = None, **more: Any
) -> Outcome:
    """Resumes with what an application would have stored as JSON."""
    assert last is not None
    history = ModelMessagesTypeAdapter.validate_json(dump(last.history))
    reference = json.loads(json.dumps(last.reference))
    return await mowa.run(agent, prompt, reference, message_history=history, **more)


# --- the whole flow (P1, P2, P13) ---


@pytest.mark.parametrize("typed", [False, True])
async def test_p1_the_example_flow_from_end_to_end(host: Host, typed: bool) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        last: Step = answer() if typed else "done"
        agent, model = agent_of(
            [propose(ref)], newest("REPORT_RESULT"), last, output_type=Answer if typed else str
        )
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.paused and outcome.result is None
        assert outcome.paused["waitingFor"][0] == {"event": "APPROVE_CALL", "allowedActors": ["HUMAN"]}
        assert kinds(outcome.history) == ["user-prompt", "tool-call", "tool-return"]

        for text in (None, '{"approved": true}', "It is approved."):  # P2
            early = await again(mowa, agent, outcome, text)
            assert early.paused == outcome.paused and early.reference == outcome.reference
            assert early.history == outcome.history
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 1

        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await again(mowa, agent, outcome)  # the effect is still open
        assert outcome.paused and len(model.calls) == 1
        effect = next(e["effectId"] for e in outcome.paused["effects"] if e["kind"] == "call_tool")
        assert not await client.effect_released(ref["caseId"], effect)
        host.person("confirm", effect)
        assert await client.effect_released(ref["caseId"], effect)
        outcome = await again(mowa, agent, outcome)

        assert not outcome.paused and outcome.result
        assert outcome.result.output == (Answer(text="done") if typed else "done")
        assert await events(client, ref) == [MOVE, "APPROVE_CALL", "REPORT_RESULT"]
        assert host.sent("mowa_propose") == 2
        # Paused twice with a newer case in between, and the model still learns of the approval.
        told = news(model.calls[-1])
        assert len(told) == 1 and [s["event"] for s in told[0]["steps"]] == ["APPROVE_CALL"]
        assert {"kind": "call_tool", "status": "DISPATCHED"} in told[0]["effects"]
        assert effect not in dump(outcome.history)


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


async def test_p13_an_ended_case_gets_a_final_answer_without_the_write_tools(host: Host) -> None:
    def ours() -> str:
        return "ours"

    async with host.client() as client:
        ref = await start(client)
        host.act(ref["caseId"], "CLOSE")
        agent, model = agent_of(*[[propose(ref)]] * 3, "done", tools=[Tool(ours)])
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref, include_start=True)
        assert outcome.result and outcome.result.output == "done" and not outcome.paused
        assert outcome.reference and outcome.reference["turn"] == "ENDED"
        assert model.offered == [(set(TOOLS) - WRITES) | {"ours"}] * 4
        assert len(said(outcome.history)) == 3 and await events(client, ref) == ["CLOSE"]


# --- other processes and crashes (P3) ---


async def in_a_new_process(host: Host, ref: Any, part: str) -> tuple[int | None, Any]:
    script = Path(scripted_pydantic.__file__)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(script),
        str(host.folder),
        ref["caseId"],
        part,
        stdout=asyncio.subprocess.PIPE,
        cwd=script.parent,
        env={**os.environ, "PYDANTIC_AI_NO_BANNER": "1"},
    )
    out, _ = await process.communicate()
    return process.returncode, json.loads(out) if out else None


async def test_p3_a_run_resumes_in_another_process(host: Host) -> None:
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
        assert [s["event"] for s in news(model.calls[0])[0]["steps"]] == before  # it was told
        assert await events(client, ref) == [*before, MOVE]
        assert outcome.paused and outcome.paused["state"] == "proposed"  # and a person must decide again
        if already_ran:
            assert (await decide(outcome))[0] != effect


# --- one write per call and per message (P4, P5), and what may be sent (P10) ---


async def test_p4_another_capability_cannot_repeat_a_write(host: Host) -> None:
    class Twice(AbstractCapability[Any]):
        async def wrap_tool_execute(
            self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any
        ) -> Any:
            await handler(args)
            return await handler(args)

    async def approve(ctx: RunContext[Any], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(approve_all=True)

    async with host.client() as client:
        ref = await start(client)
        heard: list[str] = []
        mowa = Mowa(client, HANDOFF, on_result=lambda tool, _: heard.append(tool))
        both: Any = [Twice(), HandleDeferredToolCalls(approve)]
        agent, model = agent_of([propose(ref)], "done", capabilities=both)
        outcome = await mowa.run(agent, "go", ref)
        assert codes(outcome.history) == ["COMMITTED"] and outcome.paused and len(model.calls) == 1
        assert heard == ["mowa_propose"]
        host.act(ref["caseId"], "REJECT_CALL")
        outcome = await again(mowa, agent, outcome)
        assert outcome.result and await events(client, ref) == [MOVE, "REJECT_CALL"]
        assert host.sent("mowa_propose") == 1


async def test_p5_only_the_first_write_of_a_message_is_sent(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        three = [propose(ref, "NOTE", f"n{i}") for i in range(3)]
        agent, _ = agent_of(three, newest("NOTE"), "done")
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert codes(outcome.history) == ["COMMITTED", "STALE", "STALE", "COMMITTED"]
        assert "one proposal" in answers(outcome.history)[1]["message"]
        assert host.sent("mowa_propose") == 2 and await events(client, ref) == ["NOTE", "NOTE"]


async def test_p10_bad_arguments_and_other_cases_are_refused(host: Host) -> None:
    async with host.client() as client:
        ref, other = await start(client), await start(client)
        twice = f'{{"caseId":"{other["caseId"]}","caseId":"{ref["caseId"]}","event":"NOTE"}}'
        bad: list[Step] = [
            [ToolCallPart("mowa_propose", text, "b")] for text in ("not json", "[1]", twice, "", "not json")
        ]
        elsewhere = [propose(other, "NOTE", "o")]
        extra = [propose(ref, "NOTE", "x", actor="HUMAN")]
        look = [ToolCallPart("mowa_get_case", json.dumps({"caseId": other["caseId"]}), "g")]
        agent, _ = agent_of(*bad, elsewhere, extra, look, [propose(ref, "NOTE", "b")], "done")
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        # The last one has the id of the refused calls, because some providers use ids again.
        assert codes(outcome.history) == ["INVALID_ARGUMENT"] * 7 + ["OK", "COMMITTED"]
        assert "each name once" in answers(outcome.history)[2]["message"]
        assert outcome.reference and outcome.reference["caseId"] == ref["caseId"]
        assert twice in [getattr(p, "args", None) for m in outcome.history for p in m.parts]
        assert host.sent("mowa_propose") == 1 and await events(client, other) == []


async def test_the_applications_own_tools_keep_the_frameworks_rules(host: Host) -> None:
    def ours(number: int) -> str:
        return f"number {number}"

    async with host.client() as client:
        ref = await start(client)
        calls: list[Step] = [
            [ToolCallPart("ours", text, text)] for text in ("no", '{"number": 3, "number": 4}')
        ]
        agent, model = agent_of(*calls, "done", tools=[ours])
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert outcome.result and said(outcome.history)[-1] == "number 4"
        assert model.offered[0] == {"ours", *TOOLS} - {"mowa_start_case"}


async def test_an_agent_can_start_the_case_and_is_then_bound_to_it(host: Host) -> None:
    async with host.client() as client:
        begin = [ToolCallPart("mowa_start_case", {}, f"s{i}") for i in range(2)]
        more = [ToolCallPart("mowa_start_case", "", "again")]
        agent, _ = agent_of(begin, more, newest(MOVE))
        outcome = await Mowa(client, HANDOFF).run(agent, "go", include_start=True)
        assert codes(outcome.history) == ["COMMITTED", "STALE", "INVALID_ARGUMENT", "COMMITTED"]
        assert outcome.paused and outcome.reference and host.sent("mowa_start_case") == 1
        assert outcome.reference["caseId"] == outcome.paused["caseId"]


# --- a run that is cut off (P6) ---


@pytest.mark.parametrize("milliseconds", [0, 1, 3, 6, 40])
async def test_p6_a_failing_neighbour_does_not_lose_the_step(host: Host, milliseconds: int) -> None:
    async def bad() -> str:
        await asyncio.sleep(milliseconds / 1000)
        raise ValueError("boom")

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of([propose(ref, "NOTE"), ToolCallPart("bad", {}, "b")], "done", tools=[bad])
        with pytest.raises(ValueError, match="boom") as raised:
            await mowa.run(agent, "go", ref)
        outcome = Outcome.from_error(raised.value)
        assert outcome and codes(outcome.history) == ["COMMITTED"] and await events(client, ref) == ["NOTE"]
        assert outcome.reference and outcome.reference["version"] == 1
        outcome = await again(mowa, agent, outcome, "again")
        assert outcome.result and codes(model.calls[-1]) == ["COMMITTED"] and not news(model.calls[-1])
        assert "interrupted" in str(said(model.calls[-1])) and host.sent("mowa_propose") == 1


@pytest.mark.parametrize("way", ["cancel", "wait_for", "timeout"])
async def test_p6_a_run_that_is_stopped_from_outside_waits_for_its_write(host: Host, way: str) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of([propose(ref, "NOTE")], "done")
        host.fault("mowa_propose", "hold:0.6")
        more: Any = {"timeout": 0.3} if way == "timeout" else {}
        run = asyncio.create_task(mowa.run(agent, "go", ref, **more))
        while host.sent("mowa_propose") == 0:
            await asyncio.sleep(0.005)
        if way == "cancel":
            run.cancel()
        with pytest.raises((asyncio.CancelledError, asyncio.TimeoutError, Exception)) as raised:
            await (asyncio.wait_for(run, 0.05) if way == "wait_for" else run)
        outcome = Outcome.from_error(raised.value)
        assert outcome and codes(outcome.history) == ["COMMITTED"]
        assert outcome.reference and outcome.reference["version"] == 1


async def test_from_error_knows_nothing_of_other_errors() -> None:
    error = ValueError("other")
    error.__context__ = other = KeyError()
    other.__context__ = error  # a circle must not hang it
    assert Outcome.from_error(error) is None


@pytest.mark.parametrize("problem", ["UNKNOWN", "on_result failed"])
async def test_p6_a_problem_beside_a_failing_neighbour_needs_an_operator(host: Host, problem: str) -> None:
    def fail(tool: str, result: Result) -> None:
        if problem != "UNKNOWN":
            raise ValueError("ours")

    async def bad() -> str:
        await asyncio.sleep(0.003)
        raise ValueError("boom")

    async with host.client() as client:
        ref = await start(client)
        broken = [propose(ref, "NOTE"), ToolCallPart("bad", {}, "b")]
        agent, _ = agent_of(lose(host, *broken) if problem == "UNKNOWN" else broken, tools=[bad])
        with pytest.raises(MowaOperatorError, match=problem) as raised:
            await Mowa(client, HANDOFF, on_result=fail).run(agent, "go", ref)
        assert isinstance(raised.value.__cause__, ValueError)
        assert Outcome.from_error(raised.value) is raised.value.outcome
        assert codes(raised.value.outcome.history) == ["INTERNAL" if problem == "UNKNOWN" else "COMMITTED"]


# --- an output beside the write (P7), and a stop that is swallowed (P17) ---


@pytest.mark.parametrize("strategy", ["early", "graceful", "exhaustive"])
@pytest.mark.parametrize("first", ["write", "output"])
async def test_p7_an_output_beside_the_write_does_not_hide_the_pause(
    host: Host, strategy: Any, first: str
) -> None:
    async with host.client() as client:
        ref = await start(client)
        both = [propose(ref), *answer("it is approved")]
        agent, model = agent_of(
            both if first == "write" else both[::-1],
            answer("rejected"),
            output_type=Answer,
            end_strategy=strategy,
        )
        mowa = Mowa(client, HANDOFF)
        outcome = await mowa.run(agent, "go", ref)
        sent = strategy != "early"
        assert outcome.result and bool(outcome.paused) is sent and host.sent("mowa_propose") == sent
        if sent:
            host.act(ref["caseId"], "REJECT_CALL")
            outcome = await again(mowa, agent, outcome)
            assert outcome.result and outcome.result.output == Answer(text="rejected")
            assert news(model.calls[-1])


async def test_p17_a_capability_that_swallows_the_stop_does_not_hide_the_pause(host: Host) -> None:
    class Swallow(AbstractCapability[Any]):
        async def wrap_model_request(self, ctx: Any, *, request_context: Any, handler: Any) -> ModelResponse:
            try:
                response: ModelResponse = await handler(request_context)
            except Exception:
                return ModelResponse(parts=[TextPart("all good")])
            return response

    async with host.client() as client:
        ref = await start(client)
        agent, model = agent_of([propose(ref)], capabilities=[Swallow()])
        assert (await Mowa(client, HANDOFF).run(agent, "go", ref)).paused and len(model.calls) == 1
        lost = await start(client)
        agent, _ = agent_of(lose(host, propose(lost)), capabilities=[Swallow()])
        with pytest.raises(MowaOperatorError, match="UNKNOWN"):
            await Mowa(client, HANDOFF).run(agent, "go", lost)


# --- what the model has been told (PA-21, PA-22) ---


async def test_steps_seen_only_as_a_state_are_still_news(host: Host) -> None:
    """A list of moves shows where the case is, not how it got there."""
    async with host.client() as client:
        ref = await start(client)

        def meanwhile(_: Any) -> Any:
            host.act(ref["caseId"], "CLOSE")
            return [ToolCallPart("mowa_list_actions", {"caseId": ref["caseId"]}, "l")]

        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of(meanwhile, "done", "done", "done")
        outcome = await mowa.run(agent, "go", ref)
        assert answers(outcome.history)[0]["case"]["turn"] == "ENDED" and outcome.reference == ref
        outcome = await again(mowa, agent, outcome)
        assert [s["event"] for s in news(outcome.history)[0]["steps"]] == ["CLOSE"]
        outcome = await again(mowa, agent, outcome, "and?")
        assert len(news(outcome.history)) == 1  # told once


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
        outcome = await mowa.run(agent, "go", known)
        assert outcome.paused
        host.person("confirm", outcome.paused["effects"][0]["effectId"])
        outcome = await mowa.run(agent, "go", outcome.reference)
        told = news(outcome.history)[0]
        assert told["steps"] == [] and {"kind": "call_tool", "status": "DISPATCHED"} in told["effects"]


# --- problems and limits (P14, P15) ---


def lose(host: Host, *calls: ToolCallPart) -> Step:
    """Sends the calls, loses the answer to the write, and hides the proof that it was recorded."""

    def respond(_: Any) -> Any:  # here, because each fault works once and `run` reads the case first
        host.fault("mowa_propose", "internal")
        host.fault("mowa_get_case", "no_trace")
        return list(calls)

    return respond


async def test_p14_a_lost_write_needs_an_operator_and_is_not_repeated(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of(lose(host, propose(ref)), "done")
        with pytest.raises(MowaOperatorError, match="UNKNOWN") as raised:
            await mowa.run(agent, "go", ref)
        outcome = raised.value.outcome
        assert answers(outcome.history)[0]["outcome"] == "UNKNOWN" and outcome.reference == {**ref}
        for _ in range(2):
            outcome = await again(mowa, agent, outcome)
            assert outcome.paused and outcome.paused["state"] == "proposed"
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 1

        host.act(ref["caseId"], "REJECT_CALL")
        await again(mowa, agent, outcome)
        steps = news(model.calls[-1])[0]["steps"]
        assert [s["event"] for s in steps] == [MOVE, "REJECT_CALL"]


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
        assert len(model.calls) == asked and len(answers(outcome.history)) == asked


async def test_p15_a_usage_limit_after_a_write_does_not_lose_the_pause(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of([propose(ref)])
        with pytest.raises(UsageLimitExceeded) as raised:
            await mowa.run(agent, "go", ref, usage_limits=UsageLimits(request_limit=1))
        outcome = Outcome.from_error(raised.value)
        assert outcome and codes(outcome.history) == ["COMMITTED"]
        assert (await again(mowa, agent, outcome)).paused
        assert len(model.calls) == 1 and host.sent("mowa_propose") == 1


# --- the framework's own approval step (P16) ---


@pytest.mark.parametrize("decision", ["approve", "deny", "change"])
async def test_p16_the_frameworks_approval_only_decides_whether_to_send(host: Host, decision: str) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of([propose(ref)], "done", output_type=[str, DeferredToolRequests])
        outcome = await mowa.run(agent, "go", ref, needs_approval=True)
        assert outcome.result and isinstance(outcome.result.output, DeferredToolRequests)
        assert not outcome.paused and host.sent("mowa_propose") == 0 and outcome.reference == ref
        given: Any = {
            "approve": True,
            "deny": ToolDenied("no"),
            "change": ToolApproved(override_args=propose(ref, "NOTE").args_as_dict()),
        }[decision]
        results = DeferredToolResults(approvals={"c1": given})
        outcome = await again(mowa, agent, outcome, needs_approval=True, deferred_tool_results=results)
        # An approved proposal still waits for a person at the host.
        assert bool(outcome.paused) is (decision == "approve")
        assert len(model.calls) == (1 if decision == "approve" else 2)
        recorded = {"approve": [MOVE], "deny": [], "change": ["NOTE"]}[decision]
        assert await events(client, ref) == recorded


async def test_p16_another_tools_approval_beside_the_write(host: Host) -> None:
    ran: list[int] = []

    def delete_file() -> str:
        ran.append(1)
        return "deleted"

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        both = [propose(ref), ToolCallPart("delete_file", {}, "d")]
        tools = [Tool(delete_file, requires_approval=True)]
        agent, model = agent_of(both, "done", tools=tools, output_type=[str, DeferredToolRequests])
        outcome = await mowa.run(agent, "go", ref)
        assert outcome.paused and outcome.result and isinstance(outcome.result.output, DeferredToolRequests)
        results = DeferredToolResults(approvals={"d": True})
        outcome = await again(mowa, agent, outcome, deferred_tool_results=results)
        assert outcome.paused and not ran  # so its answer is given again below
        host.act(ref["caseId"], "REJECT_CALL")
        outcome = await again(mowa, agent, outcome, deferred_tool_results=results)
        assert ran == [1] and outcome.result and outcome.result.output == "done"
        assert [s["event"] for s in news(model.calls[-1])[0]["steps"]] == ["REJECT_CALL"]
        # Nothing stands between the calls and their answers: providers refuse that.
        assert kinds(outcome.history) == [
            *["user-prompt", "tool-call", "tool-call", "tool-return", "tool-return"],
            *["user-prompt", "text"],
        ]
        assert outcome.reference and outcome.reference["version"] == 2


async def test_an_error_before_anything_ran_keeps_an_open_approval(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, _ = agent_of([propose(ref)], "done", output_type=[str, DeferredToolRequests])
        first = await mowa.run(agent, "go", ref, needs_approval=True)
        wrong = DeferredToolResults(approvals={"another": True})
        with pytest.raises(UserError) as raised:
            await again(mowa, agent, first, needs_approval=True, deferred_tool_results=wrong)
        outcome = Outcome.from_error(raised.value)
        right = DeferredToolResults(approvals={"c1": True})
        assert (await again(mowa, agent, outcome, needs_approval=True, deferred_tool_results=right)).paused
        assert host.sent("mowa_propose") == 1


# --- sharing (P11, P12), and what is not supported ---


async def test_p11_an_agent_called_from_a_tool_has_no_mowa_tools(host: Host) -> None:
    async with host.client() as client:
        ref = await start(client)
        inner, theirs = agent_of([propose(ref)], "inner")

        async def ask() -> str:
            return str((await inner.run("x")).output)

        agent, _ = agent_of([ToolCallPart("ask", {}, "n")], "done", tools=[ask])
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref)
        assert outcome.result and theirs.offered[0] == set() and host.sent("mowa_propose") == 0
        assert "inner" in said(outcome.history)


async def test_p12_several_runs_share_one_agent(host: Host) -> None:
    async with host.client() as client:
        refs = {word: await start(client) for word in ("first", "second", "third")}
        steps = [lambda messages: [propose(refs[messages[0].parts[0].content])]] * 3
        agent, _ = agent_of(*steps)
        mowa = Mowa(client, HANDOFF)
        ended = await asyncio.gather(*(mowa.run(agent, word, ref) for word, ref in refs.items()))
        assert [o.paused and o.paused["caseId"] for o in ended] == [r["caseId"] for r in refs.values()]


async def test_what_is_not_supported_is_refused_before_the_model_call(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mowa_propose() -> str:
        return "ours"

    async with host.client() as client:
        ref = await start(client)
        mowa = Mowa(client, HANDOFF)
        agent, model = agent_of("done")
        options: Any
        for options in ({"conversation": object()}, {"compact": True}):
            with pytest.raises(UserError, match=f"MO·WA: `{next(iter(options))}`"):
                await mowa.run(agent, "go", ref, **options)
        with pytest.raises(UserError, match="mowa_propose"):
            await mowa.run(Agent(model.model, tools=[mowa_propose]), "go", ref)
        monkeypatch.setattr(RunContext, "in_durable_context", property(lambda _: True))
        with pytest.raises(UserError, match="durable") as raised:
            await mowa.run(agent, "go", ref)
        outcome = Outcome.from_error(raised.value)
        assert outcome and outcome.reference == ref and outcome.history == [] and not model.calls


# --- what is kept and traced (P8, P9) ---


class Traced:
    """Keeps the spans here, so that no test can send any."""

    def __init__(self, **settings: Any) -> None:
        self.kept = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.kept))
        self.settings = InstrumentationSettings(tracer_provider=provider, **settings)

    def text(self) -> str:
        return json.dumps([json.loads(span.to_json()) for span in self.kept.get_finished_spans()])


@pytest.mark.parametrize("content", [False, True])
async def test_p8_nothing_private_is_kept_or_traced(remote: Remote, content: bool) -> None:
    host = remote.host
    host.set_facts({**PASS, "planted": "planted-fact"})
    seen: list[Any] = []
    full: list[Result] = []

    async with remote.client() as client:
        ref = await start(client)
        traced = Traced(include_content=content)
        mowa = Mowa(client, HANDOFF, on_result=lambda _, r: full.append(r), trace_content=content)
        note = json.dumps({"note": SECRET})
        agent, _ = agent_of(
            [propose(ref, payloadJson=note)],
            lambda _: [ToolCallPart("mowa_get_case", {"caseId": ref["caseId"]}, "g")],
            "done",
            capabilities=[Instrumentation(settings=traced.settings)],
        )

        class Events(AbstractCapability[Any]):
            async def after_tool_execute(
                self, ctx: Any, *, call: Any, tool_def: Any, args: Any, result: Any
            ) -> Any:
                seen.append((ctx.deps, ctx.metadata, args, result))
                return result

        more: Any = {"capabilities": [Events()], "deps": "ours"}
        outcome = await mowa.run(agent, "go", ref, **more)
        host.act(ref["caseId"], "APPROVE_CALL")
        outcome = await again(mowa, agent, outcome, **more)
        assert outcome.paused
        effect = outcome.paused["effects"][0]["effectId"]
        host.person("confirm", effect)
        outcome = await again(mowa, agent, outcome, **more)
        assert outcome.result and len(seen) == 2

        # The full result really has these, and only `on_result` got it.
        assert effect in repr([getattr(r, "data", None) for r in full])
        kept = dump(outcome.history) + json.dumps(outcome.reference) + repr(outcome.result) + repr(seen)
        for private in ("agent-token", "planted-fact", "allowlist", "planted-effect", effect):
            assert private not in kept and private not in traced.text()
        assert SECRET in kept and "mowa_propose" in traced.text()
        assert (SECRET in traced.text()) is content


async def test_p8_event_streams_hold_only_the_summary(host: Host) -> None:
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel

    seen: list[Any] = []

    async def watch(ctx: Any, stream: Any) -> None:
        async for event in stream:
            seen.append(event)

    async with host.client() as client:
        ref = await start(client)
        call = propose(ref)

        async def stream(messages: Any, info: Any) -> Any:
            yield {0: DeltaToolCall(call.tool_name, json.dumps(call.args), tool_call_id="c1")}

        agent = Agent(FunctionModel(stream_function=stream))
        outcome = await Mowa(client, HANDOFF).run(agent, "go", ref, event_stream_handler=watch)
        assert outcome.paused and "COMMITTED" in repr(seen) and "allowlist" not in repr(seen)


@pytest.mark.parametrize("way", ["agent", "run", "everywhere", "late"])
async def test_p9_a_run_whose_content_is_traced_is_refused(
    host: Host, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    class Late(AbstractCapability[Any]):
        async def for_run(self, ctx: Any) -> AbstractCapability[Any]:
            return Instrumentation(settings=traced.settings)

    async with host.client() as client:
        ref = await start(client)
        traced = Traced()  # the framework's default holds the content
        agent, model = agent_of([propose(ref, payloadJson=json.dumps({"note": SECRET}))], "done")
        mowa = Mowa(client, HANDOFF)
        first = await mowa.run(agent, "go", ref)
        host.act(ref["caseId"], "REJECT_CALL")
        more: Any = {}
        if way == "agent":
            agent.instrument = traced.settings
        elif way == "everywhere":
            monkeypatch.setattr(Agent, "_instrument_default", traced.settings)
        else:
            more["capabilities"] = [Late() if way == "late" else Instrumentation(settings=traced.settings)]
        with pytest.raises(UserError) as raised:
            await again(mowa, agent, first, **more)
        for setting in (
            "InstrumentationSettings(include_content=False)",
            "instrument_pydantic_ai",
            "trace_content=True",
        ):
            assert setting in str(raised.value)
        assert len(model.calls) == 1
        outcome = Outcome.from_error(raised.value)
        assert outcome and outcome.reference == first.reference and outcome.history == first.history
        if way != "late":  # the earlier conversation holds the payload, and is not traced either
            assert SECRET not in traced.text()


# --- the README ---


async def test_the_readme_quickstart_runs(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(PACKAGE.parent.parent / ".bin"), prepend=os.pathsep)
    host.db = tmp_path / "case.db"
    text = (PACKAGE.parents[4] / "python/pydantic-ai/README.md").read_text()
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

    def first(messages: list[ModelMessage]) -> Any:
        assert case["caseId"] in dump(messages)
        return [ToolCallPart("mowa_list_actions", {"caseId": case["caseId"]}, "l")]

    model = Scripted(first, newest(MOVE), "done").model
    assert await code["main"](model, lambda: acted.append(1)) == "done" and acted == [1]
