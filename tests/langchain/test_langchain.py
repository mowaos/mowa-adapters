"""The LangChain profile against the real host, with a scripted model (C1 to C12)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import scripted_agent
from hosts import PACKAGE, PASS, Host, Remote
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    SummarizationMiddleware,
    ToolRetryMiddleware,
)
from langchain.agents.middleware.types import omit_payload
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from mowa_adapter_core import TOOLS, Committed, History, MowaClient, Ok, Result, reference_of
from mowa_langchain import RECHECK, MowaMiddleware, MowaOperatorError
from mowa_langchain import middleware as middleware_module
from mowa_langchain.middleware import newer
from scripted import HANDOFF, bound
from scripted_agent import ScriptedChat

CONFIG: Any = {"configurable": {"thread_id": "t"}}
WRITES = {"mowa_propose", "mowa_start_case"}


@tool
async def lookup(word: str) -> str:
    """Look a word up."""
    return f"found {word}"


async def start(client: MowaClient) -> dict[str, Any]:
    result = await client.call("mowa_start_case", {})
    assert isinstance(result, Committed)
    return {"messages": [("user", "go")], "mowa": await bound(client, result.case.case_id)}


def propose(
    given: dict[str, Any], event: str = "PROPOSE_TOOL_CALL", **more: Any
) -> tuple[str, dict[str, Any]]:
    return "mowa_propose", {"caseId": given["mowa"]["caseId"], "event": event, **more}


def agent_of(
    middleware: list[Any], given: dict[str, Any], *steps: Any, **options: Any
) -> tuple[Any, ScriptedChat]:
    model = ScriptedChat(steps=list(steps), first=(given.get("mowa") or {}).get("expect", ""))
    options = {"checkpointer": InMemorySaver(), "tools": [lookup], **options}
    return create_agent(model, middleware=middleware, **options), model


async def events(client: MowaClient, given: dict[str, Any]) -> list[str]:
    result = await client.call("mowa_get_case", {"caseId": given["mowa"]["caseId"]})
    assert isinstance(result, Ok) and isinstance(result.data, History)
    return [s.event for s in result.data.steps[1:]]


def answers(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The MO·WA answers. The approval middleware may put a notice in front of one."""
    said = [m.text for m in state["messages"] if isinstance(m, ToolMessage)]
    return [json.loads(t[t.index('{"outcome"') :]) for t in said if '{"outcome"' in t]


def paused(state: dict[str, Any]) -> list[Any]:
    return [i.value for i in state.get("__interrupt__", [])]


# --- the whole flow (C1, C2, C11) ---


async def test_c1_the_example_flow_from_end_to_end(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        case_id = given["mowa"]["caseId"]
        first = [propose(given, payloadJson='{"tool":"web_search"}'), ("lookup", {"word": "x"})]
        agent, model = agent_of(
            [MowaMiddleware(client, HANDOFF)], given, first, [propose(given, "REPORT_RESULT")], "done"
        )
        state = await agent.ainvoke(given, CONFIG)
        assert paused(state)[0]["waitingFor"][0] == {"event": "APPROVE_CALL", "allowedActors": ["HUMAN"]}
        for value in ({"approved": True}, RECHECK, {"decisions": [{"type": "approve"}]}):  # C2
            state = await agent.ainvoke(Command(resume=value), CONFIG)
            assert paused(state)[0]["state"] == "proposed"
        assert host.sent("mowa_propose") == 1 and len(model.seen) == 1

        host.act(case_id, "APPROVE_CALL")
        state = await agent.ainvoke(Command(resume=RECHECK), CONFIG)
        effect = next(e["effectId"] for e in paused(state)[0]["effects"] if e["kind"] == "call_tool")
        assert not await client.effect_released(case_id, effect)
        host.person("confirm", effect)
        assert await client.effect_released(case_id, effect)
        state = await agent.ainvoke(Command(resume=RECHECK), CONFIG)

        assert not paused(state) and state["messages"][-1].text == "done"
        assert host.sent("mowa_propose") == 2
        assert await events(client, given) == ["PROPOSE_TOOL_CALL", "APPROVE_CALL", "REPORT_RESULT"]
        assert "found x" in [m.text for m in state["messages"]]
        news = [m.text for m in state["messages"] if isinstance(m, HumanMessage)][1:]
        assert len(news) == 1 and '"DISPATCHED"' in news[0] and "APPROVE_CALL" in news[0]
        assert "CASE_STARTED" not in news[0]  # only what is new
        assert effect not in "".join(m.text for m in state["messages"])


async def test_c11_an_ended_case_gets_a_final_answer_without_the_write_tools(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        middleware = MowaMiddleware(client, HANDOFF, include_start=True)
        agent, model = agent_of([middleware], given, [propose(given)], "sorry")
        await agent.ainvoke(given, CONFIG)
        host.act(given["mowa"]["caseId"], "REJECT_CALL")
        host.act(given["mowa"]["caseId"], "CLOSE")
        state = await agent.ainvoke(Command(resume=RECHECK), CONFIG)
        assert state["mowa"]["turn"] == "ENDED" and state["messages"][-1].text == "sorry"
        assert "REJECT_CALL" in model.seen[-1][-1].text and '"ENDED"' in model.seen[-1][-1].text
        assert model.offered[0] == {*TOOLS, "lookup"} and model.offered[-1] == {*TOOLS, "lookup"} - WRITES


class QuickstartChat(ScriptedChat):
    case: dict[str, Any] = {}  # noqa: RUF012

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        if not self.seen:
            self.first = self.case["expect"]
            self.steps = [[("mowa_list_cases", {})], [propose({"mowa": self.case})], "done"]
        return super()._generate(messages, *args, **kwargs)


async def test_the_readme_quickstart_runs(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(PACKAGE.parent.parent / ".bin"), prepend=os.pathsep)
    host.db = tmp_path / "case.db"
    text = (PACKAGE.parents[4] / "python/langchain/README.md").read_text()
    code: dict[str, Any] = {}
    exec(text.split("```python\n")[1].split("```")[0], code)  # noqa: S102
    model, acted = QuickstartChat(steps=[]), []
    original = code["reference_of"]

    def remember(case: Any, handoff: Any) -> Any:
        model.case = original(case, handoff)
        return model.case

    code["reference_of"] = remember
    turns = iter(["act", "confirm"])

    def person(_: str) -> str:
        if next(turns) == "act":
            host.act(model.case["caseId"], "APPROVE_CALL")
        else:
            effect = re.search(r"'effectId': '([0-9a-f]{32})'", capsys.readouterr().out)
            assert effect
            host.person("confirm", effect.group(1))
        return ""

    monkeypatch.setattr("builtins.input", person)
    state = await code["main"](model, lambda: acted.append(1))
    assert state["messages"][-1].text == "done" and acted == [1]


# --- other processes, crashes and replay (C3, C8) ---


async def in_a_new_process(host: Host, given: dict[str, Any], part: str) -> tuple[int | None, Any]:
    script = Path(scripted_agent.__file__)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(script),
        str(host.folder),
        given["mowa"]["caseId"],
        part,
        stdout=asyncio.subprocess.PIPE,
        cwd=script.parent,
    )
    out, _ = await process.communicate()
    return process.returncode, json.loads(out) if out else None


async def test_c3_a_run_resumes_in_another_process(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        _, first = await in_a_new_process(host, given, "start")
        assert first["paused"][0]["caseId"] == given["mowa"]["caseId"]
        host.act(given["mowa"]["caseId"], "REJECT_CALL")
        _, second = await in_a_new_process(host, given, "resume")
        assert second == {"paused": [], "last": "done"}
        assert await events(client, given) == ["PROPOSE_TOOL_CALL", "REJECT_CALL"]


async def test_c8_a_crash_before_the_checkpoint_does_not_repeat_the_step(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        code, _ = await in_a_new_process(host, given, "crash")
        assert code == 9 and await events(client, given) == ["PROPOSE_TOOL_CALL"]
        code, again = await in_a_new_process(host, given, "start")
        assert code == 0 and again["paused"][0]["state"] == "proposed"
        assert host.sent("mowa_propose") == 2  # sent again, with its old 'expect'
        assert await events(client, given) == ["PROPOSE_TOOL_CALL"]


async def test_c8_replay_from_before_the_write_records_nothing(host: Host) -> None:
    saver = InMemorySaver()
    async with host.client() as client:
        given = await start(client)
        steps = ([propose(given, "NOTE")], "done")
        agent, _ = agent_of([MowaMiddleware(client, HANDOFF)], given, *steps, checkpointer=saver)
        await agent.ainvoke(given, CONFIG)
        history = [s async for s in agent.aget_state_history(CONFIG)]
        before = next(s for s in history if s.next == ("tools",))
    async with host.client() as client:  # remembers nothing
        agent, _ = agent_of([MowaMiddleware(client, HANDOFF)], given, "done", checkpointer=saver)
        state = await agent.ainvoke(None, before.config)
        assert answers(state)[0]["code"] == "STALE" and state["mowa"]["version"] == 1
        assert await events(client, given) == ["NOTE"]


@pytest.mark.parametrize("already_ran", [False, True])
@pytest.mark.parametrize("back_to", ["model", "tools"])
async def test_c8_going_back_to_before_a_proposal_allows_a_second_one(
    host: Host, back_to: str, already_ran: bool
) -> None:
    """What the README warns about. The old call is refused, a new one with the new `expect` is not."""
    saver = InMemorySaver()

    async def decide(agent: Any, config: Any) -> str:
        host.act(given["mowa"]["caseId"], "APPROVE_CALL")
        (request,) = paused(await agent.ainvoke(Command(resume=RECHECK), config))
        effect: str = request["effects"][0]["effectId"]
        host.person("confirm", effect)
        assert await client.effect_released(request["caseId"], effect)
        return effect

    async with host.client() as client:
        given = await start(client)
        report = [[propose(given, "REPORT_RESULT")]] if already_ran else []
        first, _ = agent_of(
            [MowaMiddleware(client, HANDOFF)], given, [propose(given)], *report, "done", checkpointer=saver
        )
        await first.ainvoke(given, CONFIG)
        effect = ""
        if already_ran:
            effect = await decide(first, CONFIG)
            before = ["PROPOSE_TOOL_CALL", "APPROVE_CALL", "REPORT_RESULT"]
        else:
            host.act(given["mowa"]["caseId"], "REJECT_CALL")
            before = ["PROPOSE_TOOL_CALL", "REJECT_CALL"]
        assert (await first.ainvoke(Command(resume=RECHECK), CONFIG))["messages"][-1].text == "done"
        assert await events(client, given) == before
        history = [s async for s in first.aget_state_history(CONFIG)]
        point = [s for s in history if s.next == (back_to,)][-1]  # the oldest one
    async with host.client() as client:  # remembers nothing
        again = [[propose(given)]] * (2 if back_to == "model" else 1)
        second, _ = agent_of([MowaMiddleware(client, HANDOFF)], given, *again, checkpointer=saver)
        state = await second.ainvoke(None, point.config)
        assert [a.get("code", a["outcome"]) for a in answers(state)] == ["STALE", "COMMITTED"]
        assert await events(client, given) == [*before, "PROPOSE_TOOL_CALL"]
        assert paused(state)[0]["state"] == "proposed"  # and a person must decide again
        if already_ran:
            assert await decide(second, CONFIG) != effect


# --- several calls in one message (C4), and one case per conversation (LC-10) ---


async def test_c4_only_the_first_write_of_a_message_is_sent(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        three = [propose(given, "NOTE")] * 3
        agent, _ = agent_of([MowaMiddleware(client, HANDOFF)], given, three, [propose(given, "NOTE")], "done")
        state = await agent.ainvoke(given, CONFIG)
        assert [a.get("code", a["outcome"]) for a in answers(state)] == [
            "COMMITTED",
            "STALE",
            "STALE",
            "COMMITTED",
        ]
        assert answers(state)[1]["category"] == "REREAD" and "one proposal" in answers(state)[1]["message"]
        assert host.sent("mowa_propose") == 2 and await events(client, given) == ["NOTE", "NOTE"]


async def test_a_conversation_works_on_one_case(host: Host) -> None:
    async with host.client() as client:
        other = await start(client)
        there = [propose(other, "NOTE", expect=other["mowa"]["expect"])]
        look = [("mowa_get_case", {"caseId": other["mowa"]["caseId"]})]
        starts: list[Any] = [("mowa_start_case", {}), ("mowa_start_case", {})]
        steps: tuple[Any, ...] = (starts, there, look, [("mowa_start_case", {})], "done")
        given = {"messages": [("user", "go")]}
        agent, _ = agent_of([MowaMiddleware(client, HANDOFF, include_start=True)], given, *steps)
        state = await agent.ainvoke(given, CONFIG)
        said = answers(state)
        assert [a.get("code", a["outcome"]) for a in said] == [
            "COMMITTED",
            "STALE",
            "INVALID_ARGUMENT",
            "OK",
            "INVALID_ARGUMENT",
        ]
        assert state["mowa"]["caseId"] == said[0]["case"]["caseId"] != other["mowa"]["caseId"]
        assert (host.sent("mowa_start_case"), host.sent("mowa_propose")) == (2, 0)


async def test_the_application_can_change_or_clear_the_case(host: Host) -> None:
    async with host.client() as client:
        one, two = await start(client), await start(client)
        middleware = MowaMiddleware(client, HANDOFF)
        agent, _ = agent_of([middleware], one, [propose(one, "NOTE")], "a", "b", "c")
        assert (await agent.ainvoke(one, CONFIG))["mowa"]["version"] == 1
        state = await agent.ainvoke(two, CONFIG)  # a lower version, but another case
        assert state["mowa"] == two["mowa"]
        reads = host.sent("mowa_get_case")
        state = await agent.ainvoke({"messages": [("user", "go")], "mowa": None}, CONFIG)
        assert state["mowa"] is None and host.sent("mowa_get_case") == reads


def test_the_later_view_of_one_case_wins() -> None:
    def ref(case_id: str, version: int, turn: str = "READY") -> Any:
        return {"caseId": case_id, "version": version, "turn": turn}

    assert newer(None, ref("a", 1)) == ref("a", 1)
    assert newer(ref("a", 1), None) is None and newer(None, None) is None
    assert newer(ref("a", 2), ref("a", 1)) == ref("a", 2)
    assert newer(ref("a", 2), ref("a", 2, "WAITING")) == ref("a", 2, "WAITING")
    assert newer(ref("a", 9, "WAITING"), ref("b", 0)) == ref("b", 0)  # whole, not mixed


# --- LangChain's own approval step (C5) ---


def approval(mode: str) -> Any:
    options: Any = {} if mode == "batch" else {"interrupt_mode": mode}
    return HumanInTheLoopMiddleware(interrupt_on={"mowa_propose": True, "lookup": True}, **options)


@pytest.mark.parametrize("mode", ["batch", "per_call"])
@pytest.mark.parametrize("place", ["before", "after"])
@pytest.mark.parametrize("decision", ["approve", "edit", "reject", "other_case", "redirect"])
async def test_c5_a_persons_decision_about_a_call_is_followed(
    host: Host, mode: str, place: str, decision: str
) -> None:
    async with host.client() as client:
        given = await start(client)
        mowa, asks = MowaMiddleware(client, HANDOFF), approval(mode)
        step = [("lookup", {"word": "x"})] if decision == "redirect" else [propose(given)]
        agent, _ = agent_of([mowa, asks] if place == "before" else [asks, mowa], given, step, "done")
        state = await agent.ainvoke(given, CONFIG)
        assert paused(state) and host.sent("mowa_propose") == 0  # nothing goes out before the decision

        args = {**propose(given, "NOTE")[1], "expect": given["mowa"]["expect"]}
        if decision == "other_case":
            args["caseId"] = "case_00000000-0000-4000-8000-000000000000"
        edit = {"type": "edit", "edited_action": {"name": "mowa_propose", "args": args}}
        answer: Any = {"approve": {"type": "approve"}, "reject": {"type": "reject"}}.get(decision, edit)
        if decision == "redirect" and mode == "per_call":
            return  # in this mode, LangChain does not allow an edit to name another tool
        resume = answer if mode == "per_call" else {"decisions": [answer]}
        state = await agent.ainvoke(Command(resume=resume), CONFIG)

        expected = {"approve": ["PROPOSE_TOOL_CALL"], "edit": ["NOTE"], "redirect": ["NOTE"]}
        assert await events(client, given) == expected.get(decision, [])
        assert host.sent("mowa_propose") == len(expected.get(decision, []))
        if decision == "approve":  # not a MO·WA approval: the case still waits for a person
            assert state["mowa"]["turn"] == "WAITING"
        else:
            assert state["messages"][-1].text == "done"
            assert state["mowa"]["version"] == len(expected.get(decision, []))
        if decision == "other_case":
            assert answers(state)[0]["code"] == "INVALID_ARGUMENT"


async def test_c4_after_a_rejected_write_the_next_one_is_sent(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        both = [propose(given, "NOTE"), propose(given)]
        agent, _ = agent_of([MowaMiddleware(client, HANDOFF), approval("batch")], given, both)
        await agent.ainvoke(given, CONFIG)
        resume = {"decisions": [{"type": "reject"}, {"type": "approve"}]}
        state = await agent.ainvoke(Command(resume=resume), CONFIG)
        assert paused(state) and await events(client, given) == ["PROPOSE_TOOL_CALL"]


# --- problems (C6, C7) ---


@pytest.mark.parametrize(
    ("fault", "code"),
    [("new_code", "SOMETHING_NEW"), ("ignore", "RESULT_LOST"), ("facts", "HOST_FACTS_INVALID")],
)
@pytest.mark.parametrize("place", ["before", "after"])
async def test_c6_a_problem_raises_and_the_write_is_not_repeated(
    host: Host, fault: str, code: str, place: str
) -> None:
    async with host.client(call_timeout=3.0) as client:
        given = await start(client)
        both: list[Any] = [
            MowaMiddleware(client, HANDOFF),
            ToolRetryMiddleware(max_retries=2, initial_delay=0.01),
        ]
        both = both if place == "before" else both[::-1]
        agent, model = agent_of(both, given, [propose(given, "NOTE")] * 2, "done")
        if fault == "facts":
            host.facts.write_text("[]")
        else:
            host.fault("mowa_propose", fault)
        with pytest.raises(MowaOperatorError, match=code) as caught:
            await agent.ainvoke(given, CONFIG)
        assert str(host.folder) not in str(caught.value)
        for _ in range(2):
            with pytest.raises(MowaOperatorError, match=code):
                await agent.ainvoke(None, CONFIG)
        assert host.sent("mowa_propose") == 1 and len(model.seen) == 1
        state = await agent.ainvoke({"messages": [("user", "it is fixed")]}, CONFIG)  # LC-21
        assert state["messages"][-1].text == "done" and host.sent("mowa_propose") == 1
        assert "mowa_problem" not in state  # private to the middleware


async def test_two_problems_at_once_raise_too(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        both = [("mowa_list_cases", {}), ("mowa_list_actions", {"caseId": given["mowa"]["caseId"]})]
        agent, _ = agent_of([MowaMiddleware(client, HANDOFF)], given, both)
        for name, _args in both:  # a fault happens once per tool
            host.fault(name, "new_code")
        with pytest.raises(MowaOperatorError, match="SOMETHING_NEW"):
            await agent.ainvoke(given, CONFIG)


async def test_an_unreadable_case_raises(host: Host) -> None:
    seen: list[Result] = []
    async with host.client() as client:
        given = await start(client)
        middleware = MowaMiddleware(client, HANDOFF, on_result=lambda _, result: seen.append(result))
        agent, model = agent_of([middleware], given, "done")
        host.fault("mowa_get_case", "new_code")
        with pytest.raises(MowaOperatorError, match="could not be read"):
            await agent.ainvoke(given, CONFIG)
        assert not model.seen and len(seen) == 1


async def test_a_stuck_case_raises(host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    """The example flow cannot get stuck, so the turn is planted."""
    original = reference_of
    monkeypatch.setattr(middleware_module, "reference_of", lambda *a: original(*a) | {"turn": "STUCK"})
    async with host.client() as client:
        given = await start(client)
        agent, model = agent_of([MowaMiddleware(client, HANDOFF)], given, "done")
        with pytest.raises(MowaOperatorError, match="this is the case now"):
            await agent.ainvoke(given, CONFIG)
        assert not model.seen


@pytest.mark.parametrize("place", ["before", "after"])
async def test_c7_a_failing_callback_does_not_repeat_a_write(host: Host, place: str) -> None:
    runs: list[str] = []

    async def broken(tool: str, result: Result) -> None:
        runs.append(tool)
        raise OSError("a secret of the application")

    async with host.client() as client:
        given = await start(client)
        both: list[Any] = [MowaMiddleware(client, HANDOFF, on_result=broken), ToolRetryMiddleware()]
        both = both if place == "before" else both[::-1]
        agent, _ = agent_of(both, given, [propose(given, "NOTE")])
        with pytest.raises(MowaOperatorError, match="OSError") as caught:
            await agent.ainvoke(given, CONFIG)
        assert "secret" not in str(caught.value)
        assert runs == ["mowa_propose"] and await events(client, given) == ["NOTE"]
        saved = (await agent.aget_state(CONFIG)).values
        assert answers(saved)[0]["outcome"] == "COMMITTED" and saved["mowa"]["version"] == 1


async def test_another_middleware_may_answer_instead(host: Host) -> None:
    class Blocks(AgentMiddleware[Any, Any, Any]):
        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            return ToolMessage("blocked", tool_call_id=request.tool_call["id"])

    async with host.client() as client:
        given = await start(client)
        agent, _ = agent_of([MowaMiddleware(client, HANDOFF), Blocks()], given, [propose(given)], "done")
        state = await agent.ainvoke(given, CONFIG)
        assert state["messages"][-1].text == "done" and host.sent("mowa_propose") == 0


async def test_the_tools_refuse_to_run_without_their_middleware(host: Host) -> None:
    async with host.client() as client:
        with pytest.raises(RuntimeError, match="MowaMiddleware"):
            await MowaMiddleware(client, HANDOFF).tools[0].ainvoke({})


# --- summaries, saved state, sync (C9, C10, C12) ---


@pytest.mark.parametrize("place", ["before", "after"])
async def test_c9_the_case_outlives_the_messages(host: Host, place: str) -> None:
    async with host.client() as client:
        case = await start(client)
        short = SummarizationMiddleware(
            model=ScriptedChat(steps=["short"] * 9), trigger=("messages", 2), keep=("messages", 1)
        )
        both = [MowaMiddleware(client, HANDOFF), short]
        steps = ([("lookup", {"word": "x"})], [propose(case, "NOTE")], [("lookup", {"word": "y"})])
        proposal = [propose(case)]
        given = {"messages": [("user", "go")]}  # the first recorded step binds the case
        agent, model = agent_of(both if place == "before" else both[::-1], case, *steps, proposal, proposal)
        state = await agent.ainvoke(given, CONFIG)
        assert paused(state) and any("short" in m.text for m in model.seen[-1])
        assert state["mowa"]["caseId"] == case["mowa"]["caseId"]
        assert await events(client, case) == ["NOTE", "PROPOSE_TOOL_CALL"]
        # The summary dropped the newest `expect`, so one proposal was refused with the current view.
        assert host.sent("mowa_propose") == 2 and len(model.seen) == 5


async def test_c10_checkpoints_hold_no_credentials_facts_or_effect_payloads(remote: Remote) -> None:
    host = remote.host
    host.set_facts({**PASS, "policy:note": "planted-fact"})
    results: list[Result] = []
    file = host.folder / "checkpoints.db"
    async with remote.client() as client, AsyncSqliteSaver.from_conn_string(str(file)) as saver:
        given = await start(client)
        case_id = given["mowa"]["caseId"]
        look = [("mowa_get_case", {"caseId": case_id}), ("mowa_list_cases", {})]
        middleware = MowaMiddleware(client, HANDOFF, on_result=lambda _, result: results.append(result))
        first = [propose(given, payloadJson='{"x":"from-the-model"}')]
        agent, _ = agent_of([middleware], given, first, look, "done", checkpointer=saver)
        await agent.ainvoke(given, CONFIG)
        host.act(case_id, "APPROVE_CALL")
        state = await agent.ainvoke(Command(resume=RECHECK), CONFIG)
        host.person("confirm", paused(state)[0]["effects"][0]["effectId"])
        state = await agent.ainvoke(Command(resume=RECHECK), CONFIG)
        assert state["messages"][-1].text == "done"
        saved = b"".join(p.read_bytes() for p in host.folder.glob("checkpoints.db*"))
    histories = [r.data for r in results if isinstance(r, Ok) and isinstance(r.data, History)]
    assert "planted-effect" in str(histories[0].effects[0].payload)  # the callback has it all
    assert b"from-the-model" in saved  # the conversation itself is saved
    for secret in (b"agent-token", b"planted-fact", b"planted-effect"):
        assert secret not in saved, secret


async def test_c12_sync_use_fails_before_anything_is_sent(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        agent, model = agent_of([MowaMiddleware(client, HANDOFF)], given, [propose(given)])
        with pytest.raises((TypeError, NotImplementedError)):
            await asyncio.to_thread(agent.invoke, given, CONFIG)
        assert host.sent("mowa_propose") == 0 and not model.seen


async def test_without_a_checkpointer_the_write_is_recorded_and_the_run_stops(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        agent, _ = agent_of([MowaMiddleware(client, HANDOFF)], given, [propose(given)], checkpointer=None)
        assert paused(await agent.ainvoke(given))
        assert await events(client, given) == ["PROPOSE_TOOL_CALL"]


def test_the_hooks_do_not_trace_the_state() -> None:
    assert MowaMiddleware.trace_policy.process_inputs is omit_payload


async def test_the_tools_are_the_shared_ones(host: Host) -> None:
    async with host.client() as client:
        for made in MowaMiddleware(client, HANDOFF, include_start=True).tools:
            assert made.description == TOOLS[made.name].description
            assert made.args_schema == TOOLS[made.name].input_schema
