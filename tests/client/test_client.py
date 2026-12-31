"""The client against the real host (T1, T3, T8 to T10, T14, T15, T17, T18)."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
from typing import Any

import pytest
from hosts import PASS, Host, Remote
from mowa_adapter_core import (
    CaseView,
    Committed,
    History,
    MowaClient,
    MowaConnectError,
    Ok,
    Refused,
    Result,
    Unknown,
    summarize,
)
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

SPANS = InMemorySpanExporter()


@pytest.fixture(autouse=True, scope="session")
def tracing() -> None:
    """Tracing is on in every test, because the SDK then adds a trace of its own to each request."""
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(SPANS))
    trace.set_tracer_provider(provider)


async def start(mowa: MowaClient, payload: str = "{}") -> CaseView:
    result = await mowa.call("mowa_start_case", {"payloadJson": payload})
    assert isinstance(result, Committed), result
    return result.case


async def propose(mowa: MowaClient, view: CaseView, event: str = "PROPOSE_TOOL_CALL") -> Result:
    return await mowa.call("mowa_propose", {"caseId": view.case_id, "event": event, "expect": view.expect})


async def history(mowa: MowaClient, view: CaseView) -> History:
    result = await mowa.call("mowa_get_case", {"caseId": view.case_id})
    assert isinstance(result, Ok) and isinstance(result.data, History), result
    return result.data


def refused(result: Result, code: str, source: str = "ADAPTER") -> Refused:
    assert isinstance(result, Refused), result
    assert (result.code, result.source) == (code, source), result
    return result


# --- ordinary use ---


async def test_the_agents_part_of_the_example_flow(host: Host) -> None:
    async with host.client() as mowa:
        case = await start(mowa, '{"note":null}')
        step = await propose(mowa, case)
        assert isinstance(step, Committed) and step.case.state == "proposed"
        refused(await propose(mowa, step.case, "APPROVE_CALL"), "UNAUTHORIZED", "HOST")
        listed = await mowa.call("mowa_list_cases", {"limit": 5})
        assert summarize(listed)["cases"][0]["caseId"] == case.case_id
        assert [s.event for s in (await history(mowa, case)).steps] == ["CASE_STARTED", "PROPOSE_TOOL_CALL"]


async def test_t1_extra_arguments_are_refused_and_nothing_is_sent(host: Host) -> None:
    async with host.client() as mowa:
        case = await start(mowa)
        for extra in ("actor", "facts", "ctx"):
            arguments = {
                "caseId": case.case_id,
                "event": "PROPOSE_TOOL_CALL",
                "expect": case.expect,
                extra: "x",
            }
            refused(await mowa.call("mowa_propose", arguments), "INVALID_ARGUMENT")
        refused(await mowa.call("mowa_start_case", {"payloadJson": '{"a":1.0}'}), "INVALID_PAYLOAD")
        assert (host.sent("mowa_propose"), host.sent("mowa_start_case")) == (0, 1)


async def test_t3_an_actor_in_the_payload_gives_no_authority(host: Host) -> None:
    async with host.client() as mowa:
        case = await start(mowa, '{"actor":{"type":"HUMAN","id":"boss"}}')
        assert (await history(mowa, case)).steps[0].actor == "AI:ai:test-agent"


async def test_t8_an_effect_is_released_only_by_a_person(host: Host) -> None:
    async with host.client() as mowa:

        async def approved() -> tuple[str, str]:
            case = await start(mowa)
            assert isinstance(await propose(mowa, case), Committed)
            host.act(case.case_id, "APPROVE_CALL")
            effects = (await history(mowa, case)).effects
            return case.case_id, next(e.effect_id for e in effects if e.kind == "call_tool")

        case_id, effect_id = await approved()
        assert not await mowa.effect_released(case_id, effect_id)  # waiting
        assert not await mowa.effect_released(case_id, "no-such-effect")
        assert not await mowa.effect_released("case-missing", effect_id)
        host.person("confirm", effect_id)
        assert await mowa.effect_released(case_id, effect_id)
        other_case, other_effect = await approved()
        host.person("reject", other_effect, "--reason", "no")
        assert not await mowa.effect_released(other_case, other_effect)
        assert not await mowa.effect_released(other_case, effect_id)


# --- one write at a time (T9) ---


async def test_t9_parallel_proposals_record_one_step(host: Host) -> None:
    """Two clients, so two host processes on one database: each host alone could record both."""
    async with host.client() as one, host.client() as two:
        case = await start(one)
        assert isinstance(await two.call("mowa_list_actions", {"caseId": case.case_id}), Ok)
        results = await asyncio.gather(*(propose(mowa, case, "NOTE") for mowa in (one, two, one)))
        assert sorted(r.outcome for r in results) == ["COMMITTED", "REFUSED", "REFUSED"]
        for result in results:
            if isinstance(result, Refused):
                assert result.code == "STALE" and result.current and result.current.version == 1
        assert len((await history(one, case)).steps) == 2
        # Sent again, as after a replay: refused here, without asking the host to record anything.
        sent = host.sent("mowa_propose")
        refused(await propose(one, case, "NOTE"), "STALE")
        assert host.sent("mowa_propose") == sent


async def test_the_host_itself_records_one_of_two_proposals_sent_together(host: Host) -> None:
    """Straight to the host, in one write: the client's lock would hide the host's part. 0.15.0 fails."""
    pipe = asyncio.subprocess.PIPE
    process = await asyncio.create_subprocess_exec(*host.serve, env=host.env, stdin=pipe, stdout=pipe)
    assert process.stdin and process.stdout

    async def send(*requests: tuple[str, dict[str, Any]]) -> list[Any]:
        assert process.stdin and process.stdout
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
            for i, (method, params) in enumerate(requests)
        ]
        process.stdin.write(("\n".join(lines) + "\n").encode())
        return [json.loads(await process.stdout.readline())["result"] for _ in requests]

    info = {"name": "test-agent", "version": "1"}
    await send(("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": info}))
    process.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
    [started] = await send(("tools/call", {"name": "mowa_start_case", "arguments": {}}))
    case = started["structuredContent"]["case"]
    move = {"caseId": case["caseId"], "event": "NOTE", "expect": case["expect"]}
    answers = await send(*[("tools/call", {"name": "mowa_propose", "arguments": move})] * 2)
    process.stdin.close()
    await process.wait()
    assert sorted(a["structuredContent"].get("code", "recorded") for a in answers) == ["STALE", "recorded"]


async def test_a_client_that_is_behind_does_not_refuse_a_current_proposal(host: Host) -> None:
    async with host.client() as mowa:
        case = await start(mowa)
        assert isinstance(await propose(mowa, case), Committed)
        host.act(case.case_id, "REJECT_CALL")
        async with host.client(client_name="other") as other:
            current = (await history(other, case)).case
        assert isinstance(await propose(mowa, current), Committed)


# --- lost writes (T10) ---


@pytest.mark.parametrize("fault", ["swallow", "die", "internal", "recorded", "rpc_error", "wrong_shape"])
async def test_t10_a_recorded_step_with_a_lost_answer_is_found(host: Host, fault: str) -> None:
    async with host.client(call_timeout=3.0) as mowa:
        case = await start(mowa)
        host.fault("mowa_propose", fault)
        with trace.get_tracer("app").start_as_current_span("agent run") as span:
            result = await propose(mowa, case)
        assert isinstance(result, Committed), result
        assert (result.step.version, result.case.version) == (1, 1)
        assert host.sent("mowa_propose") == 1
        recorded = (await history(mowa, case)).steps[1].traceparent
        assert recorded and recorded.split("-")[1] == f"{span.get_span_context().trace_id:032x}"


async def test_t10_without_proof_a_lost_write_stays_unknown(host: Host) -> None:
    async with host.client(call_timeout=3.0) as mowa:
        case = await start(mowa)
        host.fault("mowa_propose", "ignore")
        result = await propose(mowa, case)
        assert isinstance(result, Unknown) and result.code == "RESULT_LOST"
        assert result.current and result.current.version == 0

        host.fault("mowa_propose", "internal")
        host.fault("mowa_get_case", "no_trace")
        result = await propose(mowa, case)
        assert isinstance(result, Unknown) and result.code == "INTERNAL"
        assert result.current and result.current.version == 1

        host.fault("mowa_start_case", "die")
        result = await mowa.call("mowa_start_case", {})
        assert isinstance(result, Unknown) and result.current is None
        assert (host.sent("mowa_propose"), host.sent("mowa_start_case")) == (2, 2)


async def test_a_step_made_by_someone_else_is_not_mistaken_for_the_lost_one(host: Host) -> None:
    async with host.client(call_timeout=3.0) as mowa, host.client() as other:
        case = await start(mowa)
        host.fault("mowa_propose", "ignore")
        lost = asyncio.create_task(propose(mowa, case))
        await asyncio.sleep(1)
        # Straight to the connection, past the shared lock, as another program would.
        arguments = {"caseId": case.case_id, "event": "PROPOSE_TOOL_CALL", "expect": case.expect}
        assert other._connection
        assert isinstance(await other._connection.call("mowa_propose", arguments, None), Committed)
        result = await lost
        assert isinstance(result, Unknown) and result.current and result.current.version == 1


async def test_a_local_host_that_stopped_while_idle_is_started_again(host: Host) -> None:
    async with host.client(call_timeout=5.0) as mowa:
        case = await start(mowa)
        host.fault("mowa_list_cases", "die")
        assert isinstance(await mowa.call("mowa_list_cases", {}), Ok)  # a read may be sent again
        assert host.sent("mowa_list_cases") == 2
        host.fault("mowa_list_cases", "answer_and_die")
        assert isinstance(await mowa.call("mowa_list_cases", {}), Ok)
        await asyncio.sleep(0.5)
        assert isinstance(await propose(mowa, case), Committed)
        assert host.sent("mowa_propose") == 1


async def test_t13_an_unknown_refusal_is_not_sent_again(host: Host) -> None:
    async with host.client() as mowa:
        case = await start(mowa)
        host.fault("mowa_propose", "new_code")
        result = refused(await propose(mowa, case), "SOMETHING_NEW", "HOST")
        assert result.category == "OPERATOR" and host.sent("mowa_propose") == 1


# --- hosts that do not fit (T15), or whose history changes (T17) ---


async def test_t15_a_host_without_a_tool_is_refused_before_any_call(host: Host) -> None:
    host.fault("tools/list", "hide:mowa_get_case")
    with pytest.raises(MowaConnectError) as caught:
        async with host.client():
            raise AssertionError("connected")
    assert caught.value.refused.code == "INCOMPATIBLE_HOST"
    assert host.sent("mowa_start_case") == 0


async def test_a_wrong_output_schema_does_not_hide_a_recorded_step(host: Host) -> None:
    host.fault("tools/list", "strict_output")
    async with host.client() as mowa:
        await start(mowa)


async def test_t17_a_read_that_arrives_late_does_not_replace_a_newer_view(host: Host) -> None:
    async with host.client() as mowa:
        case = await start(mowa)
        host.fault("mowa_list_actions", "hold:1.5")
        slow = asyncio.create_task(mowa.call("mowa_list_actions", {"caseId": case.case_id}))
        await asyncio.sleep(0.5)
        step = await propose(mowa, case)
        assert isinstance(step, Committed)
        late = await slow
        assert isinstance(late, Ok) and isinstance(late.data, CaseView) and late.data.version == 0
        assert isinstance(await propose(mowa, step.case, "WITHDRAW"), Committed)
        assert host.sent("mowa_list_actions") == 1  # the client still knew the newer view


async def test_t17_a_history_that_went_back_stops_writes(host: Host) -> None:
    async with host.client() as mowa:
        case = await start(mowa)
        arguments = {"caseId": case.case_id}
        assert isinstance(await mowa.call("mowa_list_actions", arguments), Ok)
        step = await propose(mowa, case)
        assert isinstance(step, Committed)
        host.fault("mowa_list_actions", "first_answer")
        refused(await mowa.call("mowa_list_actions", arguments), "HOST_INCONSISTENT")
        for view in (case, step.case):
            result = refused(await propose(mowa, view, "WITHDRAW"), "HOST_INCONSISTENT")
            assert result.category == "OPERATOR"
        assert host.sent("mowa_propose") == 1
        assert isinstance(await start(mowa), CaseView)  # other cases go on


# --- remote hosts (T18, section 8.3) ---


@pytest.mark.parametrize(
    ("token", "code"), [("person-token", "WRONG_TOKEN_KIND"), ("wrong", "UNAUTHENTICATED")]
)
async def test_t18_a_wrong_token_gives_its_own_code(remote: Remote, token: str, code: str) -> None:
    with pytest.raises(MowaConnectError) as caught:
        async with remote.client(token):
            raise AssertionError("connected")
    assert caught.value.refused.code == code
    assert caught.value.refused.category == "OPERATOR"
    assert token not in str(caught.value)


async def test_t18_an_expired_session_is_renewed_once(remote: Remote) -> None:
    async with remote.client() as mowa:
        case = await start(mowa)
        remote.faults["mowa_propose"] = "expire"
        assert isinstance(await propose(mowa, case), Committed)
        assert (remote.sent.count("mowa_propose"), remote.sent.count("initialize")) == (1, 2)
        remote.faults["mowa_list_cases"] = "always:expire"
        refused(await mowa.call("mowa_list_cases", {}), "HOST_UNAVAILABLE")
        assert remote.sent.count("initialize") == 3


@pytest.mark.parametrize("fault", ["bad_gateway", "cut", "rpc_error"])
async def test_a_remote_write_with_a_lost_answer_is_never_sent_again(remote: Remote, fault: str) -> None:
    async with remote.client() as mowa:
        case = await start(mowa)
        remote.faults["mowa_propose"] = fault
        assert isinstance(await propose(mowa, case), Committed)
        assert remote.sent.count("mowa_propose") == 1


async def test_a_busy_host(remote: Remote) -> None:
    async with remote.client() as mowa:
        case = await start(mowa)
        arguments = {"caseId": case.case_id}
        for fault in ("busy", "bad_gateway", "throttle:0"):
            remote.faults["mowa_list_actions"] = fault
            assert isinstance(await mowa.call("mowa_list_actions", arguments), Ok), fault
        remote.faults["mowa_propose"] = "busy"
        assert isinstance(await propose(mowa, case), Unknown)
        remote.faults["mowa_propose"] = "throttle:9999"
        refused(await propose(mowa, case), "HOST_UNAVAILABLE")
        remote.faults["mowa_propose"] = "throttle:0"
        assert isinstance(await propose(mowa, case), Committed)
        assert remote.sent.count("mowa_propose") == 1


async def test_a_host_that_cannot_be_reached() -> None:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{free.getsockname()[1]}/mcp"
    with pytest.raises(MowaConnectError) as caught:
        async with MowaClient.http(url, headers={"Authorization": "Bearer planted-secret"}):
            raise AssertionError("connected")
    assert caught.value.refused.code == "HOST_UNAVAILABLE"
    with pytest.raises(MowaConnectError, match="FileNotFoundError"):
        async with MowaClient.stdio("/no/such/host", client_name="test"):
            raise AssertionError("connected")
    with pytest.raises(ValueError, match="URL"):
        MowaClient.http("http://user:planted-secret@127.0.0.1/mcp")


async def test_the_clients_errors_are_not_wrapped(host: Host) -> None:
    with pytest.raises(KeyError):
        async with host.client() as mowa:
            raise KeyError("application error")
    with pytest.raises(RuntimeError):
        await mowa.call("mowa_list_cases", {})


# --- secrets (T14) ---


async def test_t14_secrets_stay_out_of_logs_traces_and_summaries(
    remote: Remote, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    SPANS.clear()
    secrets = ["agent-token", "planted-payload", "planted-fact"]
    remote.host.set_facts({**PASS, "policy:note": "planted-fact"})
    results: list[Result] = []
    async with remote.client() as mowa:
        started = await mowa.call("mowa_start_case", {"payloadJson": '{"x":"planted-payload"}'})
        assert isinstance(started, Committed)
        results += [started, await propose(mowa, started.case)]
        remote.faults["mowa_propose"] = "rpc_error"
        results.append(await propose(mowa, started.case, "WITHDRAW"))
        results += [
            await mowa.call(t, {"caseId": started.case.case_id})
            for t in ("mowa_list_actions", "mowa_get_case")
        ]
        assert "planted-payload" in remote.host.person("export", started.case.case_id)
        shown: list[Any] = [
            repr(mowa),
            repr(results),
            json.dumps([summarize(r) for r in results]),
            caplog.text,
        ]
    shown += [span.to_json() for span in SPANS.get_finished_spans()]
    assert len(shown) > 5
    for secret in secrets:
        assert not [text for text in shown if secret in text], secret


async def test_calls_at_the_same_time_over_http_each_get_their_own_answer(remote: Remote) -> None:
    async with remote.client() as mowa:
        ids = [(await start(mowa)).case_id for _ in range(3)] * 4
        results = await asyncio.gather(*(mowa.call("mowa_get_case", {"caseId": i}) for i in ids))
        found = [r.data.case.case_id for r in results if isinstance(r, Ok) and isinstance(r.data, History)]
        assert found == ids
