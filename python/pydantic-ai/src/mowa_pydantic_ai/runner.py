"""Runs a Pydantic AI agent on a MO·WA case, and stops while a person must act."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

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
from pydantic_ai import (
    Agent,
    AgentRunResult,
    FunctionToolset,
    RunContext,
    Tool,
    UserError,
    capture_run_messages,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ToolDefinition

_TRACED = (
    "MO·WA: this run would put the payloads of proposals into your traces. Set `include_content=False` "
    "where you turn tracing on: `InstrumentationSettings(include_content=False)`, or "
    "`logfire.instrument_pydantic_ai(include_content=False)`. To allow it instead, use "
    "`Mowa(..., trace_content=True)`. The model was not called."
)


@dataclass
class Outcome:
    """How a run ended."""

    reference: MowaRef | None
    """What the model was last told about the case. Store it, and pass it to the next run (PA-21)."""
    history: list[ModelMessage]
    """The conversation. Store it with the reference, and pass it as the next run's `message_history`."""
    paused: dict[str, Any] | None = None
    """`mowa.handoff/1` when a person must act at the host."""
    result: AgentRunResult[Any] | None = None
    """The framework's own result. While `paused` is set, its output was written before the host answered,
    so don't use it (PA-19)."""

    @staticmethod
    def from_error(error: BaseException) -> Outcome | None:
        """What is needed to go on after `Mowa.run` raised, also for a timeout or a cancellation (PA-26)."""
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


class _Stop(Exception):
    """Ends the framework's run before a model call. Its text is traced, so it says nothing about the case."""

    def __init__(self, *, paused: dict[str, Any] | None = None, problem: str = "") -> None:
        super().__init__("MO·WA stopped the run before the next model call")
        self.paused = paused
        self.problem = problem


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
        agent: Agent[Any, Any],
        prompt: Any = None,
        reference: MowaRef | dict[str, Any] | None = None,
        *,
        message_history: Sequence[ModelMessage] | None = None,
        include_start: bool = False,
        needs_approval: bool = False,
        **options: Any,
    ) -> Outcome:
        """`agent.run` for a MO·WA case. `options` are those of `agent.run`.

        To resume, call it again with the last outcome's `reference`, and its `history` as `message_history`.
        The prompt can then be left out.

        `needs_approval` makes the framework ask before a write is **sent**. That is not a MO·WA approval: the
        case still waits for a person at the host (AC-31).
        """
        for unsupported in ("conversation", "compact"):
            if options.get(unsupported):
                raise UserError(f"MO·WA: `{unsupported}` is not supported. Pass `message_history`.")
        given = list(message_history or ())
        ref = cast("MowaRef | None", reference)
        run = _Run(self, ref, include_start, needs_approval)
        history = given

        if ref is not None:
            try:
                result = await run.look("mowa_get_case", ref["caseId"])
            except _Stop as stop:
                raise MowaOperatorError(stop.problem, Outcome(ref, given)) from None
            assert run.view is not None  # noqa: S101
            now = run.reference(run.view)
            if now["turn"] == Turn.WAITING:
                # Without calling the framework, which would add the prompt at every early resume (PA-24).
                return Outcome(ref, given, paused=handoff_request(run.view))
            if (now["expect"], now["turn"]) != (ref["expect"], ref["turn"]):
                news = news_text(result, ref["version"], self._handoff)
                if options.get("deferred_tool_results"):
                    # Their answers must follow the calls directly, so the news waits for the model call.
                    run.news = news, now
                else:
                    history = [*given, ModelRequest(parts=[UserPromptPart(news)])]
                    run.told = now

        capabilities = [*(options.pop("capabilities", None) or ()), run]
        with capture_run_messages() as messages:
            try:
                ended = await agent.run(prompt, message_history=history, capabilities=capabilities, **options)
            except _Stop as stop:
                outcome = Outcome(run.told, list(messages), paused=stop.paused)
                if stop.paused is None:
                    raise MowaOperatorError(stop.problem, outcome) from None
                return outcome
            except BaseException as error:
                await run.settle()
                # Nothing captured: the run had not begun, so the model has not been told of the news either.
                outcome = (
                    Outcome(run.told, run.complete(messages, history)) if messages else Outcome(ref, given)
                )
                if run.problem and isinstance(error, Exception):
                    raise MowaOperatorError(run.problem, outcome) from error
                error._mowa_outcome = outcome  # type: ignore[attr-defined]
                raise

        # Without another model call: an output tool beside the write, or a tool call that was deferred.
        outcome = Outcome(run.told, ended.all_messages(), result=ended)
        if run.problem:
            raise MowaOperatorError(run.problem, outcome)
        if run.view is not None and run.turn(run.view) == Turn.WAITING:
            outcome.paused = handoff_request(run.view)
        return outcome


@dataclass(eq=False)
class _Run(AbstractCapability[Any]):
    """What one call of `Mowa.run` knows, its tools, and the check before each model call (PA-1, PA-6)."""

    mowa: Mowa
    told: MowaRef | None
    include_start: bool
    needs_approval: bool
    view: CaseView | None = None
    problem: str | None = None
    news: tuple[str, MowaRef] | None = None
    writes: dict[str, asyncio.Task[str]] = field(default_factory=dict)
    """The write sent for the model's current message, by its call's id. At most one (PA-15)."""
    refused: dict[str, Refused] = field(default_factory=dict)
    """Calls in the current message whose arguments were not one JSON object."""

    # --- reading the case: never writes ---

    async def look(self, tool: str, case_id: str) -> Ok:
        """Reads the case. Stops the run if that fails, or if nobody can move the case."""
        result = await self.mowa._client.call(tool, {"caseId": case_id})
        view = view_of(result)
        if not isinstance(result, Ok) or view is None:
            await tell(self.mowa._on_result, tool, result)
            raise _Stop(problem=f"MO·WA: the case could not be read.\n{self.content(result)}")
        self.view = view
        if self.turn(view) == Turn.STUCK:
            raise _Stop(problem=f"MO·WA: nobody can move this case.\n{self.content(result)}")
        return result

    def turn(self, view: CaseView) -> Turn:
        return turn_of(view, self.mowa._handoff)

    def reference(self, view: CaseView) -> MowaRef:
        return cast(MowaRef, reference_of(view, self.mowa._handoff))

    def content(self, result: Result) -> str:
        return content_of(result, self.mowa._handoff)

    # --- the framework's hooks ---

    async def for_run(self, ctx: RunContext[Any]) -> _Run:
        """Runs before the framework opens a span, which could hold the payloads of earlier runs (PA-31)."""
        self._check(ctx)
        return self

    async def before_run(self, ctx: RunContext[Any]) -> None:
        self._check(ctx)  # again, because another capability can turn tracing on in its `for_run`

    def _check(self, ctx: RunContext[Any]) -> None:
        if ctx.trace_include_content and not self.mowa._trace_content:
            raise UserError(_TRACED)
        if ctx.in_durable_context:
            raise UserError("MO·WA: durable execution is not supported. It can run a write again.")

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.writes.clear()
        self.refused.clear()
        if self.problem:
            raise _Stop(problem=self.problem)
        if self.view is None:
            return request_context
        await self.look("mowa_list_actions", self.view.case_id)
        turn = self.turn(self.view)
        if turn == Turn.WAITING:
            raise _Stop(paused=handoff_request(self.view))
        if self.news:
            text, self.told = self.news
            self.news = None
            ctx.enqueue(text)
        if turn == Turn.ENDED:
            # Hidden from the model only: with `prepare_tools`, calling one twice ends the run (PA-27).
            offered = request_context.model_request_parameters
            tools = [t for t in offered.function_tools if t.name not in TOOLS or not TOOLS[t.name].writes]
            parameters = dataclasses.replace(offered, function_tools=tools)
            return dataclasses.replace(request_context, model_request_parameters=parameters)
        return request_context

    async def before_tool_validate(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: str | dict[str, Any],
    ) -> str | dict[str, Any]:
        """Reads the model's own text, before the framework drops repeated names (PA-10)."""
        if tool_def.name not in TOOLS or not isinstance(args, str):
            return args
        try:
            return parse_payload(args or "{}")
        except PayloadError:
            why = "The arguments must be one JSON object, with each name once."
            self.refused[call.tool_call_id] = refuse("INVALID_ARGUMENT", why)
            return {}

    # --- the tools: the only place that writes ---

    def get_toolset(self) -> FunctionToolset[Any]:
        toolset: FunctionToolset[Any] = FunctionToolset()
        for name, tool in TOOLS.items():
            if name == START_TOOL and not self.include_start:
                continue
            toolset.add_tool(
                Tool.from_schema(
                    self._body(name),
                    name=name,
                    description=tool.description,
                    json_schema=tool.input_schema,
                    takes_ctx=True,
                    requires_approval=self.needs_approval and tool.writes,
                )
            )
        return toolset

    def _body(self, name: str) -> Callable[..., Awaitable[str]]:
        async def body(ctx: RunContext[Any], /, **arguments: Any) -> str:
            return await self._invoke(name, ctx.tool_call_id or "", arguments)

        return body

    async def _invoke(self, name: str, call_id: str, arguments: dict[str, Any]) -> str:
        if refusal := self.refused.get(call_id):
            return await self._finish(name, refusal)
        if not TOOLS[name].writes:
            return await self._finish(name, await self.mowa._client.call(name, arguments))
        if call_id not in self.writes:  # else a capability runs the same call again (PA-16)
            if refusal := self._refusal(arguments):
                return await self._finish(name, refusal)

            async def send() -> str:
                return await self._finish(name, await self.mowa._client.call(name, arguments))

            self.writes[call_id] = asyncio.create_task(send())
        return await asyncio.shield(self.writes[call_id])

    def _refusal(self, arguments: dict[str, Any]) -> Refused | None:
        bound = self.view.case_id if self.view is not None else None
        if bound is not None and arguments.get("caseId") != bound:  # a start names no case
            return refuse("INVALID_ARGUMENT", f"This conversation works only on case '{bound}'.")
        if self.writes:
            return refuse("STALE", "Only one proposal per message is sent. Read the case, then decide again.")
        return None

    async def _finish(self, name: str, result: Result) -> str:
        """Notes what a result means for the run. Never raises: that would lose the answer (PA-28)."""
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

    # --- a run that was cut off ---

    async def settle(self) -> None:
        """Waits for a write that the framework cancelled, so that its result is known (PA-17)."""
        if self.writes:
            await asyncio.wait(self.writes.values())

    def complete(self, messages: list[ModelMessage], before: list[ModelMessage]) -> list[ModelMessage]:
        """Answers the calls that were cut off: a write with what the host said (PA-18)."""
        history = list(messages)
        last = next((i for i in reversed(range(len(history))) if isinstance(history[i], ModelResponse)), None)
        if last is None:
            return history
        answered = {getattr(p, "tool_call_id", None) for m in history[last + 1 :] for p in m.parts}
        known = {getattr(p, "tool_call_id", None) for m in before[last + 1 :] for p in m.parts}
        if last < len(before) and answered == known and not self.writes:
            return history  # none of its calls ran, so one that waits for an approval still does
        parts: list[ModelRequestPart] = []
        for p in history[last].parts:
            if isinstance(p, ToolCallPart) and p.tool_call_id not in answered:
                write = self.writes.get(p.tool_call_id)
                if write and not write.cancelled() and not write.exception():
                    parts.append(ToolReturnPart(p.tool_name, write.result(), p.tool_call_id))
                else:
                    note = "This call was interrupted. Its result is not known."
                    parts.append(ToolReturnPart(p.tool_name, note, p.tool_call_id, outcome="interrupted"))
        return [*history, ModelRequest(parts=parts)] if parts else history
