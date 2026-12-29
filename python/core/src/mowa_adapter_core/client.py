"""The client that profiles use: retries, one write at a time per case, and lost writes (section 8)."""

from __future__ import annotations

import asyncio
import itertools
import json
import random
import secrets
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any, Self
from weakref import WeakValueDictionary

import httpx2
from mcp import StdioServerParameters
from opentelemetry.trace import get_current_span

from ._connection import (
    HOST_UNAVAILABLE,
    Connection,
    Failure,
    Fate,
    OpenTransport,
    http_transport,
    stdio_transport,
)
from .models import CaseView, History
from .results import (
    INCOMPATIBLE_HOST,
    RESULT_LOST,
    WRITE_TOOLS,
    Committed,
    Ok,
    Refused,
    Result,
    Unknown,
    judge_lost_proposal,
)
from .tools import prepare_arguments

ATTEMPTS = 3
_FIRST_DELAY = 0.25
_REMEMBERED_CASES = 1000
_CLOSE_SECONDS = 10.0

HOST_INCONSISTENT = "HOST_INCONSISTENT"
_STALE = "The case has changed since this 'expect' value. Nothing was sent. Here is the case as it is now."


class MowaConnectError(Exception):
    """The host cannot be used. `refused` says why."""

    def __init__(self, refused: Refused) -> None:
        super().__init__(f"{refused.code}: {refused.message}")
        self.refused = refused


class _Lock:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()


# Shared by every client in the process, because two clients can use the same local host (AC-43).
_locks: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, str, str], _Lock] = WeakValueDictionary()


@dataclass
class _Case:
    """The newest view this client has seen. Not shared: a host may show other clients other things."""

    view: CaseView | None = None
    arrived: int = 0
    inconsistent: bool = False


class MowaClient:
    """A connection to one MO·WA host, as one agent identity (AC-6). Use it with `async with`.

    Expected outcomes are values. `async with` raises `MowaConnectError` if the host cannot be used.
    """

    def __init__(
        self, transport: OpenTransport, host_key: str, client_name: str, call_timeout: float, *, local: bool
    ) -> None:
        self._transport = transport
        self._host_key = host_key
        self._client_name = client_name
        self._call_timeout = call_timeout
        self._local = local
        self._connection: Connection | None = None
        self._connecting = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self._open = False
        self._clock = itertools.count(1)
        self._cases: OrderedDict[str, _Case] = OrderedDict()

    @classmethod
    def stdio(
        cls,
        command: str,
        args: Sequence[str] = (),
        *,
        client_name: str,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        call_timeout: float = 30.0,
    ) -> Self:
        """A local host, started as a process. It records the agent as `ai:<client_name>`, a label only."""
        server = StdioServerParameters(command=command, args=list(args), env=dict(env or {}), cwd=cwd)
        key = json.dumps([command, *args, cwd])
        return cls(stdio_transport(server), key, client_name, call_timeout, local=True)

    @classmethod
    def http(
        cls,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        auth: httpx2.Auth | None = None,
        client_name: str = "mowa-adapter-core",
        connect_timeout: float = 5.0,
        call_timeout: float = 30.0,
    ) -> Self:
        """A remote host. Give the agent's credential in `headers` or `auth`, never in the URL."""
        if httpx2.URL(url).userinfo:
            raise ValueError("give the credential in headers or auth, not in the URL")
        return cls(
            http_transport(url, headers, auth, connect_timeout), url, client_name, call_timeout, local=False
        )

    async def __aenter__(self) -> Self:
        self._open = True
        for attempt in itertools.count(1):
            problem = await self._connect()
            if problem is None:
                return self
            if isinstance(problem, Refused) or attempt == ATTEMPTS:
                await self._close()
                refused = problem if isinstance(problem, Refused) else _unavailable(problem)
                raise MowaConnectError(refused)
            await _pause(problem, attempt)
        raise AssertionError("unreachable")

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self._close()

    async def _close(self) -> None:
        self._open = False
        if self._connection is not None:
            self._connection.retire()
            self._connection = None
        if self._tasks:
            _, late = await asyncio.wait(self._tasks, timeout=_CLOSE_SECONDS)
            for task in late:
                task.cancel()

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> Result:
        """Run one of the five tools with the model's arguments. Checks them first (AC-11, AC-15)."""
        if not self._open:
            raise RuntimeError("the client is not open; use 'async with'")
        ready = prepare_arguments(tool, arguments)
        if isinstance(ready, Refused):
            return ready
        if tool == "mowa_propose":
            return await self._propose(ready)
        if tool in WRITE_TOOLS:
            return await self._send(tool, ready, _new_traceparent())
        return await self._read(tool, ready)

    async def effect_released(self, case_id: str, effect_id: str) -> bool:
        """Whether a person confirmed exactly this effect, so the application may act on it (AC-32).

        False also when the host cannot be asked. The action must still be idempotent, keyed on `effect_id`.
        """
        result = await self.call("mowa_get_case", {"caseId": case_id})
        if not isinstance(result, Ok) or not isinstance(result.data, History):
            return False
        return [e.status for e in result.data.effects if e.effect_id == effect_id] == ["DISPATCHED"]

    # --- reads ---

    async def _read(self, tool: str, arguments: dict[str, Any]) -> Result:
        started = next(self._clock)
        result = await self._send(tool, arguments, None)
        view = _view_in(result)
        if view is not None and not self._remember(view, started) and isinstance(result, Ok):
            return _inconsistent(view)
        return result

    def _remember(self, view: CaseView, started: int) -> bool:
        """Keep the newest view (AC-43). False if the host's history has gone back or changed."""
        case = self._case(view.case_id)
        known = case.view
        if known is not None:
            newer = started > case.arrived  # asked after the known view arrived
            changed = view.version < known.version or (
                view.version == known.version and view.expect != known.expect
            )
            if changed and newer:
                case.inconsistent = True
                return False
            if changed or (view.version == known.version and not newer):
                return True  # answers that crossed on the way
        case.view, case.arrived = view, next(self._clock)
        return True

    def _case(self, case_id: str) -> _Case:
        case = self._cases.setdefault(case_id, _Case())
        self._cases.move_to_end(case_id)
        if len(self._cases) > _REMEMBERED_CASES:
            oldest = next((k for k, c in self._cases.items() if not c.inconsistent and c is not case), None)
            if oldest is not None:
                del self._cases[oldest]
        return case

    # --- writes ---

    async def _propose(self, arguments: dict[str, Any]) -> Result:
        case_id, expect = arguments["caseId"], arguments["expect"]
        key = (asyncio.get_running_loop(), self._host_key, case_id)
        shared = _locks.setdefault(key, _Lock())
        async with shared.lock:
            case = self._case(case_id)
            if case.inconsistent:
                return _inconsistent(case.view)
            if case.view is not None and case.view.expect != expect:
                # Either the model is behind, or another program moved the case and this client is.
                fresh = await self._read("mowa_list_actions", {"caseId": case_id})
                if not isinstance(fresh, Ok) or not isinstance(fresh.data, CaseView):
                    return fresh
                if fresh.data.expect != expect:
                    return Refused("STALE", _STALE, "ADAPTER", fresh.data)
            traceparent = _new_traceparent()
            started = next(self._clock)
            result = await self._send("mowa_propose", arguments, traceparent)
            if isinstance(result, Unknown):
                return await self._look_for(case_id, expect, traceparent, result)
            view = _view_in(result)
            if view is not None:
                self._remember(view, started)
            return result

    async def _look_for(
        self, case_id: str, expect: str, traceparent: str, lost: Unknown
    ) -> Committed | Unknown:
        """After any UNKNOWN proposal, see whether the history proves that it was recorded (AC-38, AC-62)."""
        read = await self._read("mowa_get_case", {"caseId": case_id})
        if not isinstance(read, Ok) or not isinstance(read.data, History):
            return replace(lost, current=None)
        history = read.data
        for step in history.steps:
            if step.result_hash == expect:
                found = judge_lost_proposal(history, sent_version=step.version, traceparent=traceparent)
                if isinstance(found, Committed):
                    return found
        return replace(lost, current=history.case)

    # --- sending ---

    async def _connect(self) -> Refused | Failure | None:
        async with self._connecting:
            if self._connection is not None and self._connection.alive:
                return None
            connection = Connection(self._transport, self._client_name, self._call_timeout, local=self._local)
            self._tasks.add(connection.task)
            connection.task.add_done_callback(self._tasks.discard)
            problem = await connection.opened()
            if problem is None:
                self._connection = connection
            return problem

    async def _send(self, tool: str, arguments: dict[str, Any], traceparent: str | None) -> Result:
        """Send a call, and again only where that cannot repeat a write (section 8.3)."""
        write = tool in WRITE_TOOLS
        refused_once = False
        for attempt in itertools.count(1):
            problem = await self._connect()
            answer: Result | Failure
            if problem is None:
                assert self._connection is not None  # noqa: S101
                answer = await self._connection.call(tool, arguments, traceparent)
            else:
                answer = problem
            if not isinstance(answer, Failure):
                return _about_the_right_case(answer, arguments, write)
            if answer.fate is Fate.LOST and write:
                return Unknown(RESULT_LOST, f"The answer to this write was lost: {answer.reason}.")
            once = answer.fate is Fate.EXPIRED or (write and answer.fate is Fate.THROTTLED)
            too_long = answer.retry_after is not None and answer.retry_after > self._call_timeout
            if attempt >= ATTEMPTS or (once and refused_once) or too_long:
                return _unavailable(answer)
            refused_once = refused_once or once
            if answer.fate is not Fate.EXPIRED:
                await _pause(answer, attempt)
        raise AssertionError("unreachable")


def _view_in(result: Result) -> CaseView | None:
    if isinstance(result, Ok):
        data = result.data
        return data if isinstance(data, CaseView) else data.case if isinstance(data, History) else None
    return result.case if isinstance(result, Committed) else result.current


def _about_the_right_case(result: Result, arguments: Mapping[str, Any], write: bool) -> Result:
    view, asked = _view_in(result), arguments.get("caseId")
    if view is None or asked is None or view.case_id == asked:
        return result
    message = "The host answered about another case."
    return Unknown(INCOMPATIBLE_HOST, message) if write else Refused(INCOMPATIBLE_HOST, message, "ADAPTER")


def _unavailable(failure: Failure) -> Refused:
    return Refused(HOST_UNAVAILABLE, f"The host could not be used: {failure.reason}.", "ADAPTER")


def _inconsistent(view: CaseView | None) -> Refused:
    message = "The case's history on the host has gone back or changed. No more writes are sent for it."
    return Refused(HOST_INCONSISTENT, message, "ADAPTER", view)


async def _pause(failure: Failure, attempt: int) -> None:
    if failure.retry_after is not None:
        await asyncio.sleep(failure.retry_after)
    else:
        await asyncio.sleep(_FIRST_DELAY * 2 ** (attempt - 1) * random.uniform(0.5, 1.0))  # noqa: S311


def _new_traceparent() -> str:
    """A trace id of our own, or a new child of the application's active span (AC-40). Unique per write."""
    active = get_current_span().get_span_context()
    span = secrets.token_hex(8)
    if active.is_valid:
        return f"00-{active.trace_id:032x}-{span}-{int(active.trace_flags):02x}"
    return f"00-{secrets.token_hex(16)}-{span}-00"
