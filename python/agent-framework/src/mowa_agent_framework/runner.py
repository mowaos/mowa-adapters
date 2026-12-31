"""Runs a Microsoft Agent Framework agent on a MO·WA case, and stops while a person must act."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from agent_framework import (
    Agent,
    AgentContext,
    AgentMiddleware,
    AgentResponse,
    AgentRunInputs,
    AgentSession,
    ChatContext,
    ChatMiddleware,
    ChatMiddlewareLayer,
    ChatResponse,
    FunctionInvocationContext,
    FunctionInvocationLayer,
    FunctionMiddleware,
    FunctionTool,
    Message,
    MiddlewareTermination,
    normalize_messages,
    observability,
)
from mowa_adapter_core import (
    TOOLS,
    CaseView,
    Committed,
    Handoff,
    History,
    MowaClient,
    Ok,
    PayloadError,
    Refused,
    Result,
    Turn,
    handoff_request,
    parse_payload,
    reference_of,
    turn_of,
)
from mowa_adapter_core.profile import (
    START_TOOL,
    MowaRef,
    OnResult,
    content_of,
    needs_operator,
    news_text,
    refuse,
    tell,
    view_of,
)
from mowa_adapter_core.profile import MowaOperatorError as _OperatorError

_TRACED = (
    "MO·WA: this run would put the payloads of proposals into your traces. Turn that off: remove "
    "`ENABLE_SENSITIVE_DATA=true` from the environment, and don't call `enable_sensitive_telemetry()` or "
    "pass `enable_sensitive_data=True`. To allow it instead, use `Mowa(..., trace_content=True)`. "
    "The model was not called."
)
_STORED = (
    "MO·WA: {} would leave the conversation with the model provider. A pause would then break it, because "
    "the provider still waits for a tool's answer. Keep the conversation in the session: mowa.run sets "
    "`store=False` for you. The model was not called."
)


@dataclass
class Outcome:
    """How a run ended."""

    reference: MowaRef | None
    """What the model was last told about the case. Store it with the session, and pass both to the next run
    (MA-20)."""
    paused: dict[str, Any] | None = None
    """`mowa.handoff/1` when a person must act at the host."""
    result: AgentResponse[Any] | None = None
    """The framework's own response. While `paused` is set, its text was written before the host answered,
    so don't use it (MA-27)."""

    @staticmethod
    def from_error(error: BaseException) -> Outcome | None:
        """What is needed to go on after `Mowa.run` raised, also for a timeout or a cancellation (MA-25)."""
        waiting: list[BaseException | None] = [error]
        seen: set[int] = set()
        while waiting:
            now = waiting.pop()
            if now is None or id(now) in seen:
                continue
            seen.add(id(now))
            if isinstance(found := getattr(now, "_mowa_outcome", None), Outcome):
                return found
            waiting += [now.__context__, now.__cause__]
        return None


class MowaOperatorError(_OperatorError):
    """The run needs an operator. `outcome` holds what is needed to go on afterwards."""

    def __init__(self, problem: str, outcome: Outcome) -> None:
        super().__init__(problem)
        self.outcome = self._mowa_outcome = outcome


class Mowa:
    """Runs agents on MO·WA cases. Async only."""

    def __init__(
        self,
        client: MowaClient,
        handoff: Handoff,
        *,
        on_result: OnResult | None = None,
        trace_content: bool = False,
    ) -> None:
        self._client = client
        self._handoff = handoff
        self._on_result = on_result
        self._trace_content = trace_content

    async def run(
        self,
        agent: Agent[Any],
        prompt: AgentRunInputs | None = None,
        reference: MowaRef | dict[str, Any] | None = None,
        *,
        session: AgentSession,
        include_start: bool = False,
        needs_approval: bool = False,
        middleware: Any = None,
        tools: Any = None,
        options: Mapping[str, Any] | None = None,
        **more: Any,
    ) -> Outcome:
        """`agent.run` for a MO·WA case. `more` are its other options.

        To resume, call it again with the last outcome's `reference` and the same `session`. The prompt can
        then be left out.

        `needs_approval` makes the framework ask before a write is **sent**. That is not a MO·WA approval: the
        case still waits for a person at the host (AC-31).
        """
        given = dict(options or {})
        self._check(agent, session, given, more)
        ref = cast("MowaRef | None", reference)
        run = _Run(self, ref)
        messages = normalize_messages(prompt)

        if ref is not None:
            result = await run.look("mowa_get_case", ref["caseId"])
            if result is None:
                raise MowaOperatorError(run.problem or "", Outcome(ref))
            assert run.view is not None  # noqa: S101
            now = run.reference(run.view)
            if now["turn"] == Turn.WAITING:
                # Without calling the framework, which would save the prompt at every early resume (MA-24).
                return Outcome(ref, paused=handoff_request(run.view))
            if (now["expect"], now["turn"]) != (ref["expect"], ref["turn"]):
                # An ordinary input, so it is saved. The framework puts tool answers before it.
                news = news_text(result, ref["version"], self._handoff)
                messages = [Message("user", [news]), *messages]
                run.told = now

        in_options = given.pop("tools", None)
        try:
            response = await agent.run(
                messages or None,
                session=session,
                tools=[
                    *_listed(tools if tools is not None else in_options),
                    *_tools(include_start, needs_approval),
                ],
                # Ours come last, so they are the innermost: nothing can come between them and the call.
                middleware=[*_listed(middleware), _AroundRun(run), _AroundTool(run), _AroundModel(run)],
                options=cast(Any, {**given, "store": False}),
                **more,
            )
        except BaseException as error:
            # The session does not have this turn, so the model may not know what is new. It is told again.
            outcome = Outcome(ref)
            error._mowa_outcome = outcome  # type: ignore[attr-defined]
            await run.settle()
            if run.problem and isinstance(error, Exception):
                raise MowaOperatorError(run.problem, outcome) from error
            raise

        outcome = Outcome(run.told, result=response)
        if run.problem:
            raise MowaOperatorError(run.problem, outcome)
        # Also when a middleware of the application swallowed the stop.
        if run.view is not None and run.turn(run.view) == Turn.WAITING:
            outcome.paused = handoff_request(run.view)
        return outcome

    def _check(self, agent: Any, session: Any, options: Mapping[str, Any], more: Mapping[str, Any]) -> None:
        """Refuses what would skip the pause, break it, or trace payloads. Before anything is called."""
        if not isinstance(agent, Agent) or not (
            isinstance(agent.client, FunctionInvocationLayer)
            and isinstance(agent.client, ChatMiddlewareLayer)
        ):
            raise TypeError(
                "MO·WA: this needs an `agent_framework.Agent`, with a chat client that runs tools and "
                "middleware. Otherwise the run could not pause."
            )
        if not isinstance(session, AgentSession):
            raise TypeError("MO·WA: pass a `session`, for example from `agent.create_session()`.")
        if more.get("stream"):
            raise ValueError("MO·WA: `stream=True` is not supported.")
        if session.service_session_id is not None:
            raise ValueError(_STORED.format("a session with a `service_session_id`"))
        for where in (options, agent.default_options):
            for name in ("store", "conversation_id", "continuation_token"):
                if where.get(name):
                    raise ValueError(_STORED.format(f"the option `{name}`"))
        if observability.OBSERVABILITY_SETTINGS.enable_sensitive_data and not self._trace_content:
            raise ValueError(_TRACED)


def _listed(given: Any) -> list[Any]:
    if given is None:
        return []
    return list(given) if isinstance(given, Sequence) else [given]


class _Tool(FunctionTool):
    """A MO·WA tool. `_AroundTool` answers it, so the framework never runs its body (MA-11)."""


def _tools(include_start: bool, needs_approval: bool) -> list[_Tool]:
    async def body(**_: Any) -> str:
        raise RuntimeError("MO·WA: this tool only works in mowa.run")

    return [
        _Tool(
            name=name,
            description=tool.description,
            func=body,
            input_model=dict(tool.input_schema),
            approval_mode="always_require" if needs_approval and tool.writes else "never_require",
        )
        for name, tool in TOOLS.items()
        if name != START_TOOL or include_start
    ]


@dataclass(eq=False)
class _Run:
    """What one call of `Mowa.run` knows."""

    mowa: Mowa
    told: MowaRef | None
    view: CaseView | None = None
    problem: str | None = None
    stopped: bool = False
    wrote: bool = False
    """A write was sent for the model's current message. At most one is (MA-16)."""
    texts: dict[str, list[Any]] = field(default_factory=dict)
    """The arguments of the current message's calls as the model wrote them, by `call_id`."""
    answers: dict[str, asyncio.Task[str]] = field(default_factory=dict)
    """The answer to each call, by the framework's id for it: two calls can share a `call_id` (MA-17)."""

    # --- reading the case: never writes ---

    async def look(self, tool: str, case_id: str) -> Ok | None:
        """Reads the case. Notes a problem if that fails, or if nobody can move the case."""
        result = await self.mowa._client.call(tool, {"caseId": case_id})
        view = view_of(result)
        if not isinstance(result, Ok) or view is None:
            self.problem = f"MO·WA: the case could not be read.\n{self.content(result)}"
            with contextlib.suppress(Exception):  # the problem above is the one to report
                await tell(self.mowa._on_result, tool, result)
            return None
        self.view = view
        if self.turn(view) == Turn.STUCK:
            self.problem = f"MO·WA: nobody can move this case.\n{self.content(result)}"
            return None
        return result

    def turn(self, view: CaseView) -> Turn:
        return turn_of(view, self.mowa._handoff)

    def reference(self, view: CaseView) -> MowaRef:
        return cast(MowaRef, reference_of(view, self.mowa._handoff))

    def content(self, result: Result) -> str:
        return content_of(result, self.mowa._handoff)

    # --- the tools: the only place that writes ---

    async def answer(self, name: str, arguments: Mapping[str, Any], texts: Sequence[Any]) -> str:
        """Answers one call. Never raises, because the framework would then lose the answer."""
        try:
            for text in texts:  # before the framework dropped repeated names (MA-12)
                if isinstance(text, str):
                    parse_payload(text or "{}")
        except PayloadError:
            why = "The arguments must be one JSON object, with each name once."
            return await self._finish(name, refuse("INVALID_ARGUMENT", why))
        if TOOLS[name].writes:
            if refusal := self._refusal(arguments):
                return await self._finish(name, refusal)
            self.wrote = True
        return await self._finish(name, await self.mowa._client.call(name, dict(arguments)))

    def _refusal(self, arguments: Mapping[str, Any]) -> Refused | None:
        bound = self.view.case_id if self.view is not None else None
        if bound is not None and arguments.get("caseId") != bound:  # a start names no case
            return refuse("INVALID_ARGUMENT", f"This conversation works only on case '{bound}'.")
        if self.wrote:
            return refuse("STALE", "Only one proposal per message is sent. Read the case, then decide again.")
        return None

    async def _finish(self, name: str, result: Result) -> str:
        """Notes what a result means for the run."""
        view = view_of(result)
        if view is not None and (
            view.case_id == self.view.case_id if self.view is not None else isinstance(result, Committed)
        ):
            if self.view is None or view.version >= self.view.version:
                self.view = view
            complete = isinstance(result, Committed) or (
                isinstance(result, Ok) and isinstance(result.data, History)
            )
            # Other answers show the state but not the steps that led to it, so those are still news.
            if complete and (self.told is None or view.version >= self.told["version"]):
                self.told = self.reference(view)
        if needs_operator(result):
            self.problem = self.content(result)
        try:
            await tell(self.mowa._on_result, name, result)
        except Exception as error:
            self.problem = self.problem or (
                f"The application's on_result failed ({type(error).__name__}). The host's answer is saved."
            )
        return self.content(result)

    async def settle(self) -> None:
        """Waits for calls that the framework gave up on, so that a write's result is known (MA-18)."""
        if self.answers:
            await asyncio.wait(self.answers.values())


class _AroundModel(ChatMiddleware):
    """Before each model call: reads the case, and stops while a person must act (MA-1)."""

    def __init__(self, run: _Run) -> None:
        self._run = run

    async def process(self, context: ChatContext, call_next: Callable[[], Awaitable[None]]) -> None:
        run = self._run
        run.wrote = False
        run.texts.clear()
        run.answers.clear()  # all given by now, and a provider may use an id again
        if run.view is not None and not run.problem:
            await run.look("mowa_list_actions", run.view.case_id)
        turn = run.turn(run.view) if run.view is not None else None
        if run.problem or turn == Turn.WAITING:
            run.stopped = True
            # An empty response ends the run normally, so the session is saved with the tools' answers (MA-3).
            context.result = ChatResponse(messages=[])
            return
        if turn == Turn.ENDED and context.options:
            # Hidden from the model only: a call to one is still answered (MA-26).
            offered = _listed(context.options.get("tools"))
            tools = [t for t in offered if not (isinstance(t, _Tool) and TOOLS[t.name].writes)]
            context.options = {**context.options, "tools": tools}
        await call_next()
        if isinstance(context.result, ChatResponse):
            for message in context.result.messages:
                for content in message.contents:
                    if content.type == "function_call" and content.call_id:
                        run.texts.setdefault(content.call_id, []).append(content.arguments)


class _AroundTool(FunctionMiddleware):
    """Answers the MO·WA tools itself, so that no retry, error or cancellation comes between (MA-11)."""

    def __init__(self, run: _Run) -> None:
        self._run = run

    async def process(
        self, context: FunctionInvocationContext, call_next: Callable[[], Awaitable[None]]
    ) -> None:
        tool = context.function
        if not isinstance(tool, _Tool):
            return await call_next()
        run = self._run
        call_id = str(context.metadata.get("call_id") or "")
        key = str(context.metadata.get("function_call_occurrence_id") or call_id)
        if key not in run.answers:
            approved = context.metadata.get(
                "approval_response"
            )  # for a call the model made in an earlier run
            texts = [approved.function_call.arguments] if approved else run.texts.get(call_id, [])
            arguments = cast(Mapping[str, Any], context.arguments)
            run.answers[key] = asyncio.create_task(run.answer(tool.name, arguments, texts))
        sent = run.answers[key]
        while not sent.done():
            # A cancelled call still waits, and hands over the host's answer instead of the cancellation. The
            # run itself is cancelled all the same (MA-18).
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(sent)
        context.result = sent.result()


class _AroundRun(AgentMiddleware):
    """Ends a loop around the run, such as `AgentLoopMiddleware`, once the run has stopped (MA-5)."""

    def __init__(self, run: _Run) -> None:
        self._run = run

    async def process(self, context: AgentContext, call_next: Callable[[], Awaitable[None]]) -> None:
        await call_next()
        if self._run.stopped:
            raise MiddlewareTermination()
