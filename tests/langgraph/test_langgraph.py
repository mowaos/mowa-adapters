"""The LangGraph profile against the real host, with a scripted agent (T4, T6, T7, T11, T16, L1 to L8)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import scripted
from hosts import PACKAGE, PASS, Host, Remote
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import ToolNode
from langgraph.types import CachePolicy, Command, RetryPolicy
from mowa_adapter_core import TOOLS, Committed, History, MowaClient, Ok, Refused, Result, Unknown
from mowa_langgraph import RECHECK, MowaGraph, MowaOperatorError, MowaState, mowa_tools
from scripted import HANDOFF, bound, build, calls, propose, say

CONFIG: Any = {"configurable": {"thread_id": "t"}}


async def start(client: MowaClient) -> dict[str, Any]:
    result = await client.call("mowa_start_case", {})
    assert isinstance(result, Committed)
    return {"messages": [("user", "go")], "mowa": await bound(client, result.case.case_id)}


async def events(client: MowaClient, given: dict[str, Any]) -> list[str]:
    result = await client.call("mowa_get_case", {"caseId": given["mowa"]["caseId"]})
    assert isinstance(result, Ok) and isinstance(result.data, History)
    return [s.event for s in result.data.steps[1:]]


def answers(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [json.loads(m.text) for m in state["messages"] if isinstance(m, ToolMessage)]


def paused(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [i.value for i in state.get("__interrupt__", [])]


# --- tools ---


async def test_t4_the_model_sees_the_shared_tools_with_flat_fields(host: Host) -> None:
    async with host.client() as client:
        assert {t.name for t in mowa_tools(client)} == set(TOOLS) - {"mowa_start_case"}
        for made in mowa_tools(client, include_start=True):
            shown = convert_to_openai_tool(made)["function"]
            assert shown["description"] == TOOLS[made.name].description
            assert shown["parameters"] == TOOLS[made.name].input_schema


async def test_the_tools_work_without_the_nodes(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        first = scripted.propose("PROPOSE_TOOL_CALL")(MowaState(messages=[], mowa=given["mowa"]))
        extra = scripted.propose("WITHDRAW", actor="HUMAN")(MowaState(messages=[], mowa=given["mowa"]))
        alone = ToolNode(mowa_tools(client, HANDOFF))
        state = await _alone(alone, first)
        assert answers(state)[0]["case"]["turn"] == "WAITING"
        assert state["messages"][0].artifact["turn"] == "WAITING"
        assert answers(await _alone(alone, extra))[0]["code"] == "INVALID_ARGUMENT"


async def _alone(node: ToolNode, message: Any) -> dict[str, Any]:
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(MowaState)
    builder.add_node("tools", node)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    state = await builder.compile().ainvoke({"messages": [message]})
    return {"messages": state["messages"][1:]}


# --- the whole flow (L1, T6, T7, T16, L3) ---


async def test_l1_the_example_flow_from_end_to_end(host: Host, tmp_path: Path) -> None:
    acted: list[str] = []
    async with host.client() as client:
        steps = (
            propose("PROPOSE_TOOL_CALL", payloadJson='{"tool":"web_search"}'),
            propose("REPORT_RESULT"),
            say("done"),
        )
        graph = build(MowaGraph(client, HANDOFF), *steps).compile(checkpointer=InMemorySaver())
        given = await start(client)
        case_id = given["mowa"]["caseId"]

        state = await graph.ainvoke(given, CONFIG)
        assert paused(state)[0]["waitingFor"][0] == {"event": "APPROVE_CALL", "allowedActors": ["HUMAN"]}

        for value in ({"approved": True}, RECHECK):  # nobody has approved yet
            state = await graph.ainvoke(Command(resume=value), CONFIG)
            assert paused(state)[0]["state"] == "proposed"
        assert host.sent("mowa_propose") == 1

        host.act(case_id, "APPROVE_CALL")
        state = await graph.ainvoke(Command(resume=RECHECK), CONFIG)
        request = paused(state)[0]
        effect = next(e["effectId"] for e in request["effects"] if e["kind"] == "call_tool")
        assert request["state"] == "executed" and not await client.effect_released(case_id, effect)

        host.person("confirm", effect)
        if await client.effect_released(case_id, effect):
            acted.append(effect)
        state = await graph.ainvoke(Command(resume=RECHECK), CONFIG)
        assert not paused(state) and state["messages"][-1].text == "done"
        assert acted == [effect] and host.sent("mowa_propose") == 2
        assert await events(client, given) == ["PROPOSE_TOOL_CALL", "APPROVE_CALL", "REPORT_RESULT"]

        news = [m.text for m in state["messages"] if isinstance(m, HumanMessage)][1:]
        assert len(news) == 1 and '"DISPATCHED"' in news[0] and "APPROVE_CALL" in news[0]
        assert "CASE_STARTED" not in news[0]  # only what is new
        assert effect not in "".join(m.text for m in state["messages"])

    host.person("export", case_id, "--out", str(tmp_path / "bundle.json"))
    verify = PACKAGE.parent.parent / ".bin/mowa-verify"
    process = await asyncio.create_subprocess_exec(str(verify), str(tmp_path / "bundle.json"))
    assert await process.wait() == 0


async def test_a_rejected_effect_is_shown_to_the_model_and_an_ended_case_ends_the_run(host: Host) -> None:
    async with host.client() as client:
        graph = build(MowaGraph(client, HANDOFF), propose("PROPOSE_TOOL_CALL"), say("stopped"))
        run = graph.compile(checkpointer=InMemorySaver())
        given = await start(client)
        await run.ainvoke(given, CONFIG)
        host.act(given["mowa"]["caseId"], "REJECT_CALL")
        host.act(given["mowa"]["caseId"], "CLOSE")
        state = await run.ainvoke(Command(resume=RECHECK), CONFIG)
        assert state["mowa"]["turn"] == "ENDED" and not paused(state)
        assert "REJECT_CALL" in state["messages"][-1].text and '"ENDED"' in state["messages"][-1].text


class ScriptedModel:
    """Stands in for a chat model: lists cases, proposes the tool call, and ends."""

    case: dict[str, Any]

    def bind_tools(self, tools: list[Any]) -> ScriptedModel:
        self.names = {t.name for t in tools}
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        asked = sum(isinstance(m, AIMessage) for m in messages)
        if asked == 2:
            return AIMessage("done")
        if asked == 0:
            return AIMessage("", tool_calls=[{"name": "mowa_list_cases", "args": {}, "id": "a"}])
        case = self.case
        event = "PROPOSE_TOOL_CALL"
        args = {"caseId": case["caseId"], "event": event, "expect": case["expect"]}
        return AIMessage("", tool_calls=[{"name": "mowa_propose", "args": args, "id": "b"}])


async def test_the_readme_quickstart_runs(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(PACKAGE.parent.parent / ".bin"), prepend=os.pathsep)
    host.db = tmp_path / "case.db"
    text = (PACKAGE.parents[4] / "python/langgraph/README.md").read_text()
    code: dict[str, Any] = {}
    exec(text.split("```python\n")[1].split("```")[0], code)  # noqa: S102

    model, acted = ScriptedModel(), []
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


# --- other processes, crashes and replay (L2, L4, L7, T11) ---


async def in_a_new_process(host: Host, case_id: str, part: str) -> tuple[int | None, Any]:
    pipe = asyncio.subprocess.PIPE
    script = Path(scripted.__file__)
    process = await asyncio.create_subprocess_exec(
        sys.executable, str(script), str(host.folder), case_id, part, stdout=pipe, cwd=script.parent
    )
    out, _ = await process.communicate()
    return process.returncode, json.loads(out) if out else None


async def test_l2_a_run_resumes_in_another_process(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        case_id = given["mowa"]["caseId"]
        _, first = await in_a_new_process(host, case_id, "start")
        assert first["paused"][0]["caseId"] == case_id
        host.act(case_id, "REJECT_CALL")
        _, second = await in_a_new_process(host, case_id, "resume")
        assert second == {"paused": [], "last": "done"}
        assert await events(client, given) == ["PROPOSE_TOOL_CALL", "REJECT_CALL"]


async def test_l7_a_crash_before_the_checkpoint_does_not_repeat_the_step(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        code, _ = await in_a_new_process(host, given["mowa"]["caseId"], "crash")
        assert code == 9 and await events(client, given) == ["PROPOSE_TOOL_CALL"]
        code, again = await in_a_new_process(host, given["mowa"]["caseId"], "start")
        assert code == 0 and again["paused"][0]["state"] == "proposed"
        assert host.sent("mowa_propose") == 2  # sent again, with its old 'expect'
        assert await events(client, given) == ["PROPOSE_TOOL_CALL"]


async def test_l4_replay_from_before_the_write_records_nothing(host: Host) -> None:
    saver = InMemorySaver()
    async with host.client() as client:
        given = await start(client)
        graph = build(MowaGraph(client, HANDOFF), propose("NOTE"), say("done")).compile(checkpointer=saver)
        await graph.ainvoke(given, CONFIG)
        history = [s async for s in graph.aget_state_history(CONFIG)]
        before = next(s for s in history if s.next == ("mowa_tools",))
    async with host.client() as client:  # remembers nothing
        graph = build(MowaGraph(client, HANDOFF), propose("NOTE"), say("done")).compile(checkpointer=saver)
        state = await graph.ainvoke(None, before.config)
        assert answers(state)[0]["code"] == "STALE"
        assert state["mowa"]["version"] == 1 and state["messages"][-1].text == "done"
        assert await events(client, given) == ["NOTE"]


@pytest.mark.parametrize("already_ran", [False, True])
@pytest.mark.parametrize("back_to", ["agent", "mowa_tools"])
async def test_l4_going_back_to_before_a_proposal_allows_a_second_one(
    host: Host, back_to: str, already_ran: bool
) -> None:
    """What the README warns about. The old call is refused, a new one with the new `expect` is not."""
    saver = InMemorySaver()

    async def decide(graph: Any, config: Any) -> str:
        host.act(given["mowa"]["caseId"], "APPROVE_CALL")
        (request,) = paused(await graph.ainvoke(Command(resume=RECHECK), config))
        effect: str = request["effects"][0]["effectId"]
        host.person("confirm", effect)
        assert await client.effect_released(request["caseId"], effect)
        return effect

    async with host.client() as client:
        given = await start(client)
        steps = (propose("PROPOSE_TOOL_CALL"), propose("REPORT_RESULT"), say("done"))
        graph = build(MowaGraph(client, HANDOFF), *(steps if already_ran else (steps[0], steps[2])))
        first = graph.compile(checkpointer=saver)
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
        move = propose("PROPOSE_TOOL_CALL")
        graph = build(MowaGraph(client, HANDOFF), move, move, say("done"))
        second = graph.compile(checkpointer=saver)
        state = await second.ainvoke(None, point.config)
        assert [a.get("code", a["outcome"]) for a in answers(state)] == ["STALE", "COMMITTED"]
        assert await events(client, given) == [*before, "PROPOSE_TOOL_CALL"]
        assert paused(state)[0]["state"] == "proposed"  # and a person must decide again
        if already_ran:
            assert await decide(second, CONFIG) != effect


# --- several calls in one message (L5), and one case per conversation (LG-8) ---


async def test_l5_two_proposals_in_one_message_record_one_step(host: Host) -> None:
    async with host.client() as client:
        given = await start(client)
        twice = calls(("mowa_propose", {"event": "NOTE"}), ("mowa_propose", {"event": "NOTE"}))
        state = await build(MowaGraph(client, HANDOFF), twice, say("done")).compile().ainvoke(given)
        assert [a["outcome"] for a in answers(state)] == ["COMMITTED", "REFUSED"]
        assert await events(client, given) == ["NOTE"]


async def test_a_conversation_works_on_one_case(host: Host) -> None:
    async with host.client() as client:
        other = (await start(client))["mowa"]
        starts = calls(("mowa_start_case", {}), ("mowa_start_case", {}))
        there = propose("NOTE", caseId=other["caseId"], expect=other["expect"])
        look = calls(("mowa_get_case", {"caseId": other["caseId"]}))
        graph = build(MowaGraph(client, HANDOFF, include_start=True), starts, there, look, say("done"))
        state = await graph.compile().ainvoke({"messages": [("user", "go")]})
        first, second, third, fourth = answers(state)
        assert first["outcome"] == "COMMITTED" and fourth["outcome"] == "OK"
        assert second["code"] == third["code"] == "INVALID_ARGUMENT"
        assert state["mowa"]["caseId"] == first["case"]["caseId"] != other["caseId"]
        assert (host.sent("mowa_start_case"), host.sent("mowa_propose")) == (2, 0)

        graph = build(MowaGraph(client, HANDOFF), calls(("mowa_start_case", {})), say("done"))
        state = await graph.compile().ainvoke({"messages": [("user", "go")]})
        assert answers(state)[0]["code"] == "INVALID_ARGUMENT"  # not offered


async def test_other_tools_run_beside_the_mowa_tools(host: Host) -> None:
    @tool
    async def lookup(word: str) -> str:
        """Look a word up."""
        return json.dumps({"found": word})

    async with host.client() as client:
        profile = MowaGraph(client, HANDOFF, other_tools=[lookup])
        assert "lookup" in {t.name for t in profile.tools}
        both = calls(("lookup", {"word": "x"}), ("mowa_propose", {"event": "NOTE"}))
        state = await build(profile, both, say("done")).compile().ainvoke(await start(client))
        assert {json.dumps(a)[:12] for a in answers(state)} == {'{"found": "x', '{"outcome": '}


# --- problems (L8) ---


@pytest.mark.parametrize(
    ("fault", "code"),
    [("new_code", "SOMETHING_NEW"), ("ignore", "RESULT_LOST"), ("facts", "HOST_FACTS_INVALID")],
)
async def test_l8_a_problem_raises_and_the_write_is_not_repeated(host: Host, fault: str, code: str) -> None:
    """Even with retries and caching switched on for the whole graph."""
    seen: list[Result] = []
    async with host.client(call_timeout=3.0) as client:
        given = await start(client)
        profile = MowaGraph(client, HANDOFF, on_result=lambda _, result: seen.append(result))
        again = calls(("mowa_propose", {"event": "NOTE"}), ("mowa_propose", {"event": "NOTE"}))
        builder = build(profile, again, say("done"))
        builder.set_node_defaults(retry_policy=RetryPolicy(retry_on=Exception), cache_policy=CachePolicy())
        graph = builder.compile(checkpointer=InMemorySaver(), cache=InMemoryCache())
        if fault == "facts":
            host.facts.write_text("[]")
        else:
            host.fault("mowa_propose", fault)
        with pytest.raises(MowaOperatorError, match=code) as caught:
            await graph.ainvoke(given, CONFIG)
        assert "/srv/" not in str(caught.value) and str(host.folder) not in str(caught.value)
        with pytest.raises(MowaOperatorError):
            await graph.ainvoke(None, CONFIG)
        assert host.sent("mowa_propose") == 1
        problem = seen[0]
        assert isinstance(problem, Refused | Unknown) and problem.code == code


async def test_a_failing_callback_does_not_repeat_a_write(host: Host) -> None:
    runs: list[str] = []

    def broken(tool: str, result: Result) -> None:
        runs.append(tool)
        raise OSError("the application's own problem")

    async with host.client() as client:
        builder = build(MowaGraph(client, HANDOFF, on_result=broken), propose("NOTE"), say("done"))
        builder.set_node_defaults(retry_policy=RetryPolicy(retry_on=Exception))
        given = await start(client)
        with pytest.raises(OSError, match="own problem"):
            await builder.compile().ainvoke(given)
        assert runs == ["mowa_propose"]  # the node was not retried
        assert host.sent("mowa_propose") == 1 and await events(client, given) == ["NOTE"]


async def test_l8_a_problem_reaches_the_operator_node(host: Host) -> None:
    reached: list[str] = []

    async def operator(state: MowaState) -> None:
        reached.append(state["messages"][-1].text)

    async with host.client() as client:
        for tool_name in ("mowa_propose", "mowa_get_case"):  # in the node that writes, and in the gate
            graph = build(MowaGraph(client, HANDOFF, operator="help"), propose("NOTE"))
            graph.add_node("help", operator)
            given = await start(client)
            host.fault(tool_name, "new_code")
            await graph.compile().ainvoke(given)
    assert len(reached) == 2 and all("SOMETHING_NEW" in text for text in reached)


async def test_the_gate_never_answers_from_a_cache(host: Host) -> None:
    async with host.client() as client:
        builder = build(MowaGraph(client, HANDOFF), propose("PROPOSE_TOOL_CALL"), say("done"))
        builder.set_node_defaults(cache_policy=CachePolicy())
        graph = builder.compile(checkpointer=InMemorySaver(), cache=InMemoryCache())
        given = await start(client)
        await graph.ainvoke(given, CONFIG)
        reads = host.sent("mowa_get_case")
        for _ in range(2):
            assert paused(await graph.ainvoke(Command(resume=RECHECK), CONFIG))
        assert host.sent("mowa_get_case") >= reads + 2


# --- what is saved (L6) ---


async def test_l6_checkpoints_hold_no_credentials_facts_or_effect_payloads(remote: Remote) -> None:
    host = remote.host
    host.set_facts({**PASS, "policy:note": "planted-fact"})
    results: list[Result] = []
    file = host.folder / "checkpoints.db"
    async with remote.client() as client, AsyncSqliteSaver.from_conn_string(str(file)) as saver:
        look = calls(("mowa_get_case", {}), ("mowa_list_cases", {}))
        steps = (propose("PROPOSE_TOOL_CALL", payloadJson='{"x":"from-the-model"}'), look, say("done"))
        profile = MowaGraph(client, HANDOFF, on_result=lambda _, result: results.append(result))
        graph = build(profile, *steps).compile(checkpointer=saver)
        given = await start(client)
        await graph.ainvoke(given, CONFIG)
        host.act(given["mowa"]["caseId"], "APPROVE_CALL")
        state = await graph.ainvoke(Command(resume=RECHECK), CONFIG)
        host.person("confirm", paused(state)[0]["effects"][0]["effectId"])
        state = await graph.ainvoke(Command(resume=RECHECK), CONFIG)
        assert state["messages"][-1].text == "done"
        saved = b"".join(p.read_bytes() for p in host.folder.glob("checkpoints.db*"))
    assert any(
        isinstance(r, Ok) and "planted-effect" in str(getattr(r.data, "effects", [None])[0].payload)
        for r in results
        if isinstance(r, Ok) and isinstance(r.data, History)
    )  # the callback has it all
    assert b"from-the-model" in saved  # the conversation itself is saved
    for secret in (b"agent-token", b"planted-fact", b"planted-effect"):
        assert secret not in saved, secret
