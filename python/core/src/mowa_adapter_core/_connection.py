"""One MCP connection to a host, and what each way of failing says about the call.

The official SDK does the protocol work (AC-56). This module adds what a lost write needs: whether
a request can have reached the host, and the HTTP status that the SDK does not pass on (AC-59).
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import ConnectionClosedError, MCPError, RequestTimeoutError, SessionNotFoundError
from mcp.types import Implementation, PaginatedRequestParams
from pydantic import ValidationError

from .results import INCOMPATIBLE_HOST, WRITE_TOOLS, Refused, Result, Unknown, read_answer
from .tools import TOOLS

HOST_UNAVAILABLE = "HOST_UNAVAILABLE"
_CODE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_ADAPTER_CODES = {"INVALID_ARGUMENT", "INVALID_PAYLOAD", "STALE"}
_NEVER_SENT = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout)

OpenTransport = Callable[[], AbstractAsyncContextManager[Any]]


class Fate(Enum):
    """What is known about a request that got no answer from the host's tool."""

    NOT_SENT = auto()  # nothing reached the host
    EXPIRED = auto()  # refused before handling: the MCP session is gone
    THROTTLED = auto()  # refused before handling: too many requests
    LOST = auto()  # it may have been handled


@dataclass(frozen=True)
class Failure:
    fate: Fate
    reason: str
    retry_after: float | None = None


@dataclass
class _Exchange:
    """Follows one request through the SDK, which runs its HTTP call in the caller's context."""

    traceparent: str | None = None
    status: int | None = None
    code: str | None = None
    retry_after: float | None = None


_exchange: ContextVar[_Exchange | None] = ContextVar("mowa_exchange", default=None)


async def _set_traceparent(message: Any, call_next: Any) -> Any:
    """Our trace goes on last (AC-40). The SDK sets its own when tracing is on, and it may not be unique."""
    exchange = _exchange.get()
    if exchange is not None and exchange.traceparent and message.method == "tools/call":
        message = message.with_meta({"traceparent": exchange.traceparent})
    return await call_next(message)


async def _note_response(response: httpx2.Response) -> None:
    exchange = _exchange.get()
    if exchange is None or response.request.method != "POST":
        return
    exchange.status, exchange.code, exchange.retry_after = response.status_code, None, None
    if response.status_code == 403:
        with suppress(httpx2.HTTPError, ValueError):
            body = json.loads(await response.aread())
            code = body.get("code") if isinstance(body, dict) else None
            if isinstance(code, str) and _CODE.fullmatch(code) and code not in _ADAPTER_CODES:
                exchange.code = code
    elif response.status_code == 429:
        with suppress(ValueError):
            exchange.retry_after = max(0.0, float(int(response.headers.get("retry-after", ""))))


def http_transport(
    url: str, headers: Mapping[str, str] | None, auth: httpx2.Auth | None, connect_timeout: float
) -> OpenTransport:
    @asynccontextmanager
    async def open_transport() -> Any:
        # The read timeout only bounds an idle stream; each call has its own, shorter timeout.
        timeout = httpx2.Timeout(connect_timeout, read=300.0, write=30.0)
        hooks = {"response": [_note_response]}
        async with (
            httpx2.AsyncClient(headers=headers, auth=auth, timeout=timeout, event_hooks=hooks) as http,
            streamable_http_client(url, http_client=http, keep_open_on_network_error=True) as streams,
        ):
            yield streams

    return open_transport


def stdio_transport(server: StdioServerParameters) -> OpenTransport:
    return lambda: stdio_client(server)


class Connection:
    """An MCP session, owned by one task from start to end, as the SDK's cancel scopes require."""

    def __init__(
        self, transport: OpenTransport, client_name: str, call_timeout: float, *, local: bool
    ) -> None:
        self._transport = transport
        self._info = Implementation(name=client_name, version="0")
        self._timeout = call_timeout
        self._local = local
        self._session: ClientSession | None = None
        self._ready: asyncio.Future[Refused | Failure | None] = asyncio.get_running_loop().create_future()
        self._closing = asyncio.Event()
        self._in_flight = 0
        self.alive = False
        self.task = asyncio.create_task(self._run())

    async def opened(self) -> Refused | Failure | None:
        """Wait for the handshake. None means the connection is ready."""
        try:
            return await asyncio.shield(self._ready)
        except asyncio.CancelledError:
            self.retire()
            raise

    def retire(self) -> None:
        """Take no new calls, and close when those under way are done."""
        self.alive = False
        if self._in_flight == 0:
            self._closing.set()

    async def _run(self) -> None:
        reason = "the connection to the host could not be opened"
        try:
            async with (
                self._transport() as streams,
                ClientSession(
                    streams[0],
                    streams[1],
                    read_timeout_seconds=self._timeout,
                    client_info=self._info,
                    middleware=[_set_traceparent],
                    # Its errors would come after the host has acted. `read_answer` checks the shape.
                    validate_tool_results=False,
                ) as session,
            ):
                problem = await self._handshake(session)
                self._session, self.alive = session, problem is None
                self._ready.set_result(problem)
                if problem is None:
                    await self._closing.wait()
        except Exception as exc:
            # Only the type: the text of some HTTP errors quotes header values.
            reason = f"{reason} ({type(exc).__name__})"
        finally:
            self.alive = False
            if not self._ready.done():
                self._ready.set_result(Failure(Fate.NOT_SENT, reason))

    async def _handshake(self, session: ClientSession) -> Refused | Failure | None:
        exchange = _Exchange()
        _exchange.set(exchange)
        try:
            await session.initialize()
            offered: dict[str, Any] = {}
            cursor: str | None = None
            while True:
                page = await session.list_tools(
                    params=PaginatedRequestParams(cursor=cursor) if cursor else None
                )
                offered |= {tool.name: tool.input_schema for tool in page.tools}
                cursor = page.next_cursor
                if not cursor:
                    break
        except (ValidationError, RuntimeError):
            return Refused(INCOMPATIBLE_HOST, "The host does not speak a supported MCP version.", "ADAPTER")
        except Exception as exc:
            problem = _explain(exc, exchange)
            if isinstance(problem, Failure) and problem.fate is not Fate.THROTTLED:
                return Failure(Fate.NOT_SENT, problem.reason)  # no tool was called yet
            return problem
        return _check_tools(offered)

    async def call(self, tool: str, arguments: dict[str, Any], traceparent: str | None) -> Result | Failure:
        """Send one tool call, once."""
        assert self._session is not None  # noqa: S101
        write = tool in WRITE_TOOLS
        exchange = _Exchange()
        token = _exchange.set(exchange)
        self._in_flight += 1
        try:
            if write and self._local and not await self._answers_ping():
                self.retire()
                return Failure(Fate.NOT_SENT, "the host's process has ended")
            exchange.traceparent = traceparent
            answer = await self._session.call_tool(tool, arguments)
            return read_answer(tool, answer.structured_content, is_error=bool(answer.is_error))
        except (ValidationError, RuntimeError) as exc:
            message = f"The host's answer is not a valid tool result ({type(exc).__name__})."
            return (
                Unknown(INCOMPATIBLE_HOST, message)
                if write
                else Refused(INCOMPATIBLE_HOST, message, "ADAPTER")
            )
        except Exception as exc:
            problem = _explain(exc, exchange)
            if isinstance(exc, SessionNotFoundError) or (
                isinstance(exc, ConnectionClosedError) and exc.__cause__ is None
            ):
                self.retire()
            if isinstance(problem, Refused) and problem.source == "HOST" and write:
                return Unknown(problem.code, problem.message)  # AC-62
            return problem
        finally:
            _exchange.reset(token)
            self._in_flight -= 1
            if not self.alive:
                self.retire()

    async def _answers_ping(self) -> bool:
        """Whether a local host still runs. If it stopped while idle, a write would otherwise be UNKNOWN."""
        assert self._session is not None  # noqa: S101
        try:
            await self._session.send_ping()
        except (ConnectionClosedError, RequestTimeoutError, TimeoutError):
            return False
        except MCPError:
            return True  # an error answer is an answer
        return True


def _explain(exc: Exception, exchange: _Exchange) -> Refused | Failure:
    """What an exception from the SDK means for the request (sections 8.1 and 8.3)."""
    status = exchange.status
    if status == 401:
        return Refused("UNAUTHENTICATED", "The host did not accept the credential.", "ADAPTER")
    if status == 403:
        return Refused(
            exchange.code or "FORBIDDEN", "The host refused this credential (HTTP 403).", "ADAPTER"
        )
    if isinstance(exc, SessionNotFoundError):
        return Failure(Fate.EXPIRED, "the MCP session has expired")
    if status == 429:
        return Failure(Fate.THROTTLED, "the host is receiving too many requests", exchange.retry_after)
    if status in (502, 503, 504):
        return Failure(Fate.LOST, f"HTTP {status}")
    if isinstance(exc, ConnectionClosedError) and isinstance(exc.__cause__, _NEVER_SENT):
        return Failure(Fate.NOT_SENT, f"the host cannot be reached ({type(exc.__cause__).__name__})")
    if isinstance(exc, ConnectionClosedError | RequestTimeoutError | TimeoutError):
        return Failure(Fate.LOST, f"no answer came ({type(exc).__name__})")
    if isinstance(exc, MCPError):
        return Refused("HOST_ERROR", f"The host answered with MCP error {exc.code}: {exc.message}", "HOST")
    return Failure(Fate.LOST, f"no answer came ({type(exc).__name__})")


def _check_tools(offered: Mapping[str, Any]) -> Refused | None:
    """AC-9: the host has the five tools, with the fields this adapter sends and no others required."""
    for tool in TOOLS.values():
        if tool.name not in offered:
            return Refused(INCOMPATIBLE_HOST, f"The host has no tool {tool.name}.", "ADAPTER")
        schema = offered[tool.name]
        ours = {"payload" if name == "payloadJson" else name for name in tool.input_schema["properties"]}
        missing = ours - set(schema.get("properties", {}))
        extra = set(schema.get("required", [])) - ours
        if missing or extra:
            names = ", ".join(sorted(missing | extra))
            return Refused(
                INCOMPATIBLE_HOST, f"The host's {tool.name} has different fields: {names}.", "ADAPTER"
            )
    return None
