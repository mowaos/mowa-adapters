"""One middleware for `create_agent`: it brings the MO·WA tools, and pauses while a person must act."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Annotated, Any, NotRequired, cast

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    ToolCallRequest,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from mowa_adapter_core import (
    TOOLS,
    Committed,
    Handoff,
    History,
    MowaClient,
    Ok,
    Refused,
    Result,
    Turn,
    handoff_request,
    reference_of,
)
from mowa_langgraph import MowaOperatorError, MowaRef
from mowa_langgraph.profile import (
    START_TOOL,
    OnResult,
    content_of,
    make_tool,
    needs_operator,
    news_of,
    refuse,
    tell,
    view_of,
)

_PROPOSE = "mowa_propose"


def newer(old: MowaRef | None, new: MowaRef | None) -> MowaRef | None:
    """Calls that run at the same time update the state together: keep the later view of one case.

    `None` and another case always replace what was there, and as a whole. Only the application sends those.
    """
    if old is None or new is None or old["caseId"] != new["caseId"]:
        return new
    return new if new["version"] >= old["version"] else old


def last(old: str | None, new: str | None) -> str | None:
    return new


class MowaAgentState(AgentState[Any]):
    mowa: NotRequired[Annotated[MowaRef | None, newer]]
    mowa_problem: NotRequired[Annotated[str | None, PrivateStateAttr, last]]


@dataclass
class _Running:
    """One tool call while it runs. Shared between the hook around the tool and the tool itself."""

    ref: MowaRef | None
    may_write: bool
    result: Result | None = None
    callback_error: str | None = None


# The tool finds its call here and not in its arguments, so that the checks apply to the arguments that
# are really used, wherever another middleware changes them (LC-3).
_running: ContextVar[_Running | None] = ContextVar("mowa_running", default=None)


class MowaMiddleware(AgentMiddleware[MowaAgentState, Any, Any]):
    """Lets an agent made with `create_agent` work on a MO·WA case.

    The agent needs a checkpointer, or a paused run cannot be resumed. Async only.
    """

    state_schema = MowaAgentState
    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(
        self,
        client: MowaClient,
        handoff: Handoff,
        *,
        include_start: bool = False,
        on_result: OnResult | None = None,
    ) -> None:
        super().__init__()
        self._client = client
        self._handoff = handoff
        self._on_result = on_result
        names = [name for name in TOOLS if include_start or name != START_TOOL]
        self._writes = {_PROPOSE, START_TOOL} & set(names)
        self.tools = [make_tool(name, self._call, handoff) for name in names]

    # --- before the model: never writes ---

    async def abefore_agent(self, state: MowaAgentState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Runs for new input only, not when a run is resumed or repeated (LC-21)."""
        return {"mowa_problem": None} if state.get("mowa_problem") else None

    async def abefore_model(self, state: MowaAgentState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Raises here, and not in the tool step: what that step did is then already saved."""
        if problem := state.get("mowa_problem"):
            raise MowaOperatorError(problem)
        ref = state.get("mowa")
        if ref is None:
            return None
        result = await self._client.call("mowa_get_case", {"caseId": ref["caseId"]})
        if not isinstance(result, Ok) or not isinstance(result.data, History):
            await tell(self._on_result, "mowa_get_case", result)
            raise MowaOperatorError(
                f"MO·WA: the case could not be read.\n{content_of(result, self._handoff)}"
            )
        view = result.data.case
        now = cast(MowaRef, reference_of(view, self._handoff))
        while now["turn"] == Turn.WAITING:
            # A resume runs this hook again from its start. `interrupt` then returns once for every earlier
            # resume, whatever its value, and pauses again after that. Only the case ends this loop.
            interrupt(handoff_request(view))
        news = news_of(result, ref["version"], self._handoff)
        if now["turn"] == Turn.STUCK:
            raise MowaOperatorError(news.text)
        update: dict[str, Any] = {"mowa": now}
        if (now["expect"], now["turn"]) != (ref["expect"], ref["turn"]):
            update["messages"] = [news]
        return update

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """A case that has ended still gets a final answer, but no more proposals (LC-18)."""
        ref = cast(MowaAgentState, request.state).get("mowa")
        if ref is not None and ref["turn"] == Turn.ENDED:
            offered = [t for t in request.tools if isinstance(t, dict) or t.name not in self._writes]
            request = request.override(tools=offered)
        return await handler(request)

    # --- the tools: the only place that writes ---

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        state = cast(MowaAgentState, request.state)
        first = self._first_write(state["messages"])
        running = _Running(state.get("mowa"), first in (None, request.tool_call["id"]))
        token = _running.set(running)
        try:
            answer = await handler(request)
        finally:
            _running.reset(token)
        if running.result is None or not isinstance(answer, ToolMessage):
            return answer  # not a MO·WA tool, or another middleware answered instead
        update = self._update(running)
        return Command(update={"messages": [answer], **update}) if update else answer

    def _first_write(self, messages: list[AnyMessage]) -> str | None:
        """The one write of the model's last message that may be sent: the first without an answer (LC-11)."""
        answered: set[str] = set()
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                answered.add(message.tool_call_id)
            if isinstance(message, AIMessage):
                waiting = [c for c in message.tool_calls if c["id"] not in answered]
                return next((c["id"] for c in waiting if c["name"] in self._writes), None)
        return None

    def _update(self, running: _Running) -> dict[str, Any]:
        """Built from the result itself, never from the message, which others may change (LC-9)."""
        result, ref = running.result, running.ref
        assert result is not None  # noqa: S101
        update: dict[str, Any] = {}
        view = view_of(result)
        if view is not None and (view.case_id == ref["caseId"] if ref else isinstance(result, Committed)):
            update["mowa"] = reference_of(view, self._handoff)
        if needs_operator(result):
            update["mowa_problem"] = content_of(result, self._handoff)
        elif running.callback_error:
            update["mowa_problem"] = (
                f"The application's on_result failed ({running.callback_error}). The host's answer is saved."
            )
        return update

    async def _call(self, tool: str, arguments: dict[str, Any]) -> Result:
        running = _running.get()
        if running is None:
            raise RuntimeError("This tool works only in an agent that has its MowaMiddleware.")
        result = running.result = self._refusal(tool, arguments, running) or await self._client.call(
            tool, arguments
        )
        try:
            await tell(self._on_result, tool, result)
        except Exception as error:  # raised later: here it would lose the answer (LC-20)
            running.callback_error = type(error).__name__
        return result

    def _refusal(self, tool: str, arguments: dict[str, Any], running: _Running) -> Refused | None:
        if tool not in self._writes:
            return None
        ref = running.ref
        if ref is not None and arguments.get("caseId") != ref["caseId"]:  # a start names no case
            return refuse("INVALID_ARGUMENT", f"This conversation works only on case '{ref['caseId']}'.")
        if not running.may_write:
            return refuse("STALE", "Only one proposal per message is sent. Read the case, then decide again.")
        return None
