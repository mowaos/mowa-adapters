"""Runs an agent of the OpenAI Agents SDK on a MO·WA case, and stops while a person must act."""

from __future__ import annotations

import asyncio
import dataclasses
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, cast

from agents import (
    Agent,
    AgentsException,
    FunctionTool,
    ItemHelpers,
    RunConfig,
    RunErrorHandlers,
    RunHooks,
    Runner,
    RunResult,
    RunState,
    Session,
    ToolApprovalItem,
    TResponseInputItem,
    UserError,
)
from agents.run import DEFAULT_MAX_TURNS
from agents.tool_context import ToolContext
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


@dataclass
class Outcome:
    """How a run ended."""

    reference: MowaRef | None
    """What the model was last told about the case. Store it, and pass it to the next run (OA-16)."""
    history: list[TResponseInputItem]
    """The conversation, for an application that uses no session. Pass it to the next run."""
    paused: dict[str, Any] | None = None
    """`mowa.handoff/1` when a person must act at the host."""
    result: RunResult | None = None
    """The SDK's own result. A run that was stopped for a person has none."""


class MowaOperatorError(_OperatorError):
    """The run needs an operator. `outcome` holds what is needed to go on afterwards."""

    def __init__(self, problem: str, outcome: Outcome) -> None:
        super().__init__(problem)
        self.outcome = outcome


class _Stop(AgentsException):
    """Ends the SDK's run before a model call. Its text is traced, so it says nothing about the case."""

    def __init__(self, *, paused: dict[str, Any] | None = None, problem: str = "") -> None:
        super().__init__("MO·WA stopped the run before the next model call")
        self.paused = paused
        self.problem = problem


@dataclass
class _Run:
    """What one call of `Mowa.run` knows. Not kept on `Mowa`, which can serve several runs at once (OA-5)."""

    mowa: Mowa
    told: MowaRef | None
    agent: Any
    """The agent whose model call the hook saw last. An agent used as a tool never gets here."""
    view: CaseView | None = None
    problem: str | None = None
    wrote: bool = False
    """The model's current message has already sent its one write (OA-12)."""
    writes: list[asyncio.Task[str]] = field(default_factory=list)

    async def settle(self) -> None:
        """Waits for a write that the SDK cancelled, so that its result is known (OA-13)."""
        if self.writes:
            await asyncio.wait(self.writes)


_running: ContextVar[_Run | None] = ContextVar("mowa_openai_agents_run", default=None)


class Mowa:
    """Gives agents the MO·WA tools, and runs them. Async only."""

    def __init__(
        self,
        client: MowaClient,
        handoff: Handoff,
        *,
        on_result: OnResult | None = None,
        trace_sensitive_data: bool = False,
    ) -> None:
        self._client = client
        self._handoff = handoff
        self._on_result = on_result
        self._trace_sensitive_data = trace_sensitive_data

    def tools(self, *, include_start: bool = False, needs_approval: bool = False) -> list[FunctionTool]:
        """The tools for an `Agent`. They work only in a run started with `run`.

        `needs_approval` makes the SDK ask before a write is **sent**. That is not a MO·WA approval: the
        case still waits for a person at the host (AC-31).
        """
        names = [name for name in TOOLS if include_start or name != START_TOOL]
        return [self._tool(name, needs_approval and TOOLS[name].writes) for name in names]

    async def run(
        self,
        agent: Agent[Any],
        given: str | list[TResponseInputItem] | RunState[Any],
        reference: MowaRef | dict[str, Any] | None = None,
        *,
        session: Session | None = None,
        context: Any = None,
        max_turns: int | None = DEFAULT_MAX_TURNS,
        hooks: RunHooks[Any] | None = None,
        run_config: RunConfig | None = None,
        error_handlers: RunErrorHandlers[Any] | None = None,
    ) -> Outcome:
        """`Runner.run` for a MO·WA case. To resume, call it again with the last outcome's `reference`.

        With a session, `given` can then be `[]`; without one, pass the outcome's `history`.
        """
        state = given if isinstance(given, RunState) else None
        if state is not None and (state._conversation_id or state._previous_response_id):
            raise UserError("MO·WA: conversations kept by OpenAI's server are not supported (OA-20).")
        items = [] if isinstance(given, RunState) else ItemHelpers.input_to_new_input_list(given)
        ref = cast("MowaRef | None", reference)
        run = _Run(self, ref, agent=state._current_agent if state is not None else None)

        if ref is not None:
            try:
                result = await self._look(run, "mowa_get_case", ref["caseId"])
            except _Stop as stop:
                raise MowaOperatorError(stop.problem, Outcome(ref, items)) from None
            assert run.view is not None  # noqa: S101
            now = self._reference(run.view)
            if state is None:  # a saved state takes no new messages, so its next run brings the news
                if now["turn"] == Turn.WAITING:
                    # Without calling the SDK, which would save the input at every early resume (OA-19).
                    return Outcome(ref, items, paused=handoff_request(run.view))
                if (now["expect"], now["turn"]) != (ref["expect"], ref["turn"]):
                    news = news_text(result, ref["version"], self._handoff)
                    items.append({"role": "user", "content": news})
                    run.told = now

        config = dataclasses.replace(
            run_config or RunConfig(),
            trace_include_sensitive_data=self._trace_sensitive_data,
            tool_not_found_behavior="return_error_to_model",  # for a withdrawn write tool (OA-21)
        )
        token = _running.set(run)
        try:
            ended = await Runner.run(
                agent,
                state if state is not None else items,
                session=session,
                context=context,
                max_turns=max_turns,
                hooks=_Guard(run, hooks),
                run_config=config,
                error_handlers=error_handlers,
            )
        except _Stop as stop:
            outcome = Outcome(run.told, _history(stop, items), paused=stop.paused)
            if stop.paused is None:
                raise MowaOperatorError(stop.problem, outcome) from None
            return outcome
        except Exception as error:
            await run.settle()
            if run.problem:
                # The conversation may lack the last answers, so the next run starts from the old reference.
                raise MowaOperatorError(run.problem, Outcome(ref or run.told, items)) from error
            raise
        finally:
            await run.settle()
            _running.reset(token)

        # Without another model call: an SDK approval is open, or the agent stops after a tool.
        outcome = Outcome(run.told, ended.to_input_list(), result=ended)
        if run.problem:
            raise MowaOperatorError(run.problem, outcome)
        if run.view is not None and self._turn(run.view) == Turn.WAITING:
            outcome.paused = handoff_request(run.view)
        return outcome

    # --- reading the case: never writes ---

    async def _look(self, run: _Run, tool: str, case_id: str) -> Ok:
        """Reads the case. Stops the run if that fails, or if nobody can move the case."""
        result = await self._client.call(tool, {"caseId": case_id})
        view = view_of(result)
        if not isinstance(result, Ok) or view is None:
            await tell(self._on_result, tool, result)
            text = f"MO·WA: the case could not be read.\n{content_of(result, self._handoff)}"
            raise _Stop(problem=text)
        run.view = view
        if self._turn(view) == Turn.STUCK:
            raise _Stop(problem=f"MO·WA: nobody can move this case.\n{content_of(result, self._handoff)}")
        return result

    def _turn(self, view: CaseView) -> Turn:
        return turn_of(view, self._handoff)

    def _reference(self, view: CaseView) -> MowaRef:
        return cast(MowaRef, reference_of(view, self._handoff))

    # --- the tools: the only place that writes ---

    def _tool(self, name: str, needs_approval: bool) -> FunctionTool:
        tool = TOOLS[name]

        async def invoke(context: ToolContext[Any], arguments: str) -> str:
            return await self._invoke(name, context, arguments)

        def enabled(context: Any, agent: Any) -> bool:
            run = _running.get()
            return run is None or run.view is None or self._turn(run.view) != Turn.ENDED

        return FunctionTool(
            name=name,
            description=tool.description,
            params_json_schema=tool.input_schema,
            on_invoke_tool=invoke,
            strict_json_schema=False,  # strict mode has no optional parameters; the core checks them
            is_enabled=enabled if tool.writes else True,
            needs_approval=needs_approval,
        )

    async def _invoke(self, name: str, context: ToolContext[Any], text: str) -> str:
        run = _running.get()
        if run is None or run.mowa is not self:
            raise UserError(
                "MO·WA tools work only in a run started with `run()` of the Mowa object they came from. "
                "Nothing was sent."
            )
        if context.agent is not run.agent:
            # The hook does not reach that agent, so it would go on while a person must act.
            run.problem = (
                "MO·WA tools do not work in an agent that is used as a tool. Use a handoff. Nothing was sent."
            )
            return content_of(refuse("NESTED_AGENT", "Not available here."), self._handoff)
        try:
            arguments = parse_payload(text or "{}")
        except PayloadError:
            why = "The arguments must be one JSON object, with each name once."
            return await self._finish(run, name, refuse("INVALID_ARGUMENT", why))
        if not TOOLS[name].writes:
            return await self._finish(run, name, await self._client.call(name, arguments))
        if refusal := self._refusal(run, arguments):
            return await self._finish(run, name, refusal)
        run.wrote = True

        async def send() -> str:
            return await self._finish(run, name, await self._client.call(name, arguments))

        task = asyncio.create_task(send())
        run.writes.append(task)
        return await asyncio.shield(task)

    def _refusal(self, run: _Run, arguments: dict[str, Any]) -> Refused | None:
        bound = run.view.case_id if run.view is not None else None
        if bound is not None and arguments.get("caseId") != bound:  # a start names no case
            return refuse("INVALID_ARGUMENT", f"This conversation works only on case '{bound}'.")
        if run.wrote:
            return refuse("STALE", "Only one proposal per message is sent. Read the case, then decide again.")
        return None

    async def _finish(self, run: _Run, name: str, result: Result) -> str:
        """Notes what a result means for the run. Never raises: that would lose the answer (OA-22)."""
        view = view_of(result)
        if view is not None and (
            view.case_id == run.view.case_id if run.view is not None else isinstance(result, Committed)
        ):
            if run.view is None or view.version >= run.view.version:
                run.view = view
            complete = isinstance(result, Committed) or (
                isinstance(result, Ok) and isinstance(result.data, History)
            )
            # Other answers show the state but not the steps that led to it, so those are still news.
            if complete and (run.told is None or view.version >= run.told["version"]):
                run.told = self._reference(view)
        if needs_operator(result):
            run.problem = content_of(result, self._handoff)
        try:
            await tell(self._on_result, name, result)
        except Exception as error:
            run.problem = run.problem or (
                f"The application's on_result failed ({type(error).__name__}). The host's answer is saved."
            )
        return content_of(result, self._handoff)


def _history(stop: _Stop, items: list[TResponseInputItem]) -> list[TResponseInputItem]:
    data = stop.run_data
    if data is None:
        return items
    return [
        *ItemHelpers.input_to_new_input_list(data.input),
        # An approval that was asked for is not part of the conversation, only of a saved RunState.
        *(i.to_input_item() for i in data.new_items if not isinstance(i, ToolApprovalItem)),
    ]


class _Guard(RunHooks[Any]):
    """Reads the case before every model call of every agent in the run (OA-1), then calls the
    application's own hooks."""

    def __init__(self, run: _Run, hooks: RunHooks[Any] | None) -> None:
        self._run = run
        self._hooks: RunHooks[Any] = hooks or RunHooks()

    async def on_llm_start(self, context: Any, agent: Any, system_prompt: Any, input_items: Any) -> None:
        run = self._run
        run.agent, run.wrote = agent, False
        if run.problem:
            raise _Stop(problem=run.problem)
        if run.view is not None:
            await run.mowa._look(run, "mowa_list_actions", run.view.case_id)
            if run.mowa._turn(run.view) == Turn.WAITING:
                raise _Stop(paused=handoff_request(run.view))
        await self._hooks.on_llm_start(context, agent, system_prompt, input_items)

    async def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
        await self._hooks.on_llm_end(*args, **kwargs)

    async def on_agent_start(self, *args: Any, **kwargs: Any) -> None:
        await self._hooks.on_agent_start(*args, **kwargs)

    async def on_agent_end(self, *args: Any, **kwargs: Any) -> None:
        await self._hooks.on_agent_end(*args, **kwargs)

    async def on_handoff(self, *args: Any, **kwargs: Any) -> None:
        await self._hooks.on_handoff(*args, **kwargs)

    async def on_tool_start(self, *args: Any, **kwargs: Any) -> None:
        await self._hooks.on_tool_start(*args, **kwargs)

    async def on_tool_end(self, *args: Any, **kwargs: Any) -> None:
        await self._hooks.on_tool_end(*args, **kwargs)
