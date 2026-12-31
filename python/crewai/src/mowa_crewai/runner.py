"""Runs one CrewAI agent on a MO·WA case, and stops while a person must act."""

from __future__ import annotations

import asyncio
import copy
import threading
from collections.abc import Coroutine, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

from crewai import Agent
from crewai.agent.llm_routing import copy_for_run
from crewai.events.listeners.tracing.utils import (
    is_tracing_enabled_in_context,
    set_suppress_tracing_messages,
    should_enable_tracing,
    should_suppress_tracing_messages,
)
from crewai.events.utils.console_formatter import set_suppress_console_output, should_suppress_console_output
from crewai.hooks.dispatch import HookAborted, InterceptionPoint, scoped_hooks
from crewai.lite_agent_output import LiteAgentOutput
from crewai.telemetry.tracing.context import get_trace_session
from crewai.tools import BaseTool
from crewai.tools.base_tool import _never_cache_function
from crewai.utilities.pydantic_schema_utils import create_model_from_schema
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
from pydantic import BaseModel, PrivateAttr

Message = dict[str, Any]
T = TypeVar("T")

_TRACED = (
    "MO·WA: CrewAI's tracing is on, and it would send the payloads of proposals to CrewAI. Set the "
    "environment variable `CREWAI_TRACING_ENABLED=false`, and don't use `tracing=True` on a flow around this "
    "run. To allow it instead, use `Mowa(..., trace_content=True)`. The model was not called."
)
_ONE_AGENT = (
    "MO·WA: `mowa.run` takes one CrewAI `Agent`, not a {}. A crew, task or flow cannot pause and resume "
    "without the risk of repeating a step. Let crews work before or after the agent, for example in the "
    "steps of a `Flow`. See 'One agent, not a crew' in the README of mowa-crewai."
)
_NO_TOOL_CALLING = (
    "MO·WA: this model has no native tool calling, so CrewAI would read proposals from its prose. "
    "Use a model that supports function calling."
)
_GO_ON = "Go on with the case."
# Not saved: the first marks CrewAI's prompt cache, the second holds objects of Google's SDK.
_NOT_KEPT = ("cache_breakpoint", "raw_tool_call_parts")


@dataclass
class Outcome:
    """How a run ended."""

    reference: MowaRef | None
    """What the model was last told about the case. Store it, and pass it to the next run (CW-17)."""
    history: list[Message]
    """The conversation, as plain JSON. Store it with the reference, and pass it to the next run."""
    paused: dict[str, Any] | None = None
    """`mowa.handoff/1` when a person must act at the host."""
    result: LiteAgentOutput | None = None
    """CrewAI's own result. While `paused` is set, its answer was written without the check, so don't use it
    (CW-16)."""

    @staticmethod
    def from_error(error: BaseException) -> Outcome | None:
        """What is needed to go on after `Mowa.run` raised, also for a time limit or cancellation (CW-21)."""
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


class _Stop(HookAborted):
    """Ends CrewAI's run before a model call. CrewAI swallows every other exception from a hook (CW-2).

    CrewAI's events carry its text, so it says nothing about the case.
    """

    def __init__(
        self, *, paused: dict[str, Any] | None = None, problem: str = "", error: BaseException | None = None
    ) -> None:
        super().__init__("MO·WA stopped the run before the next model call", source="mowa")
        self.paused = paused
        self.problem = problem
        self.error = error


class Mowa:
    """Runs agents on MO·WA cases. Async only."""

    def __init__(
        self,
        client: MowaClient,
        handoff: Handoff,
        *,
        on_result: OnResult | None = None,
        trace_content: bool = False,
        console: bool = False,
    ) -> None:
        """`console` lets CrewAI print the run, payloads included. `trace_content` allows CrewAI's tracing."""
        self._client = client
        self._handoff = handoff
        self._on_result = on_result
        self._trace_content = trace_content
        self._console = console

    async def run(
        self,
        agent: Agent,
        prompt: str | None = None,
        reference: MowaRef | dict[str, Any] | None = None,
        *,
        history: Sequence[Message] | None = None,
        include_start: bool = False,
        response_format: type[BaseModel] | None = None,
    ) -> Outcome:
        """`agent.kickoff_async` for a MO·WA case.

        To resume, call it again with the last outcome's `reference` and `history`. The prompt can then be
        left out.
        """
        self._check(agent)
        given = list(history or ())
        ref = cast("MowaRef | None", reference)
        run = _Run(self, ref, given, prompt, include_start)

        if ref is not None:
            try:
                result = await run.look("mowa_get_case", ref["caseId"])
            except _Stop as stop:
                raise MowaOperatorError(stop.problem, Outcome(ref, given)) from None
            assert run.view is not None  # noqa: S101
            now = run.reference(run.view)
            if now["turn"] == Turn.WAITING:
                return Outcome(ref, given, paused=handoff_request(run.view))  # without the agent (CW-20)
            if (now["expect"], now["turn"]) != (ref["expect"], ref["turn"]):
                run.news = news_text(result, ref["version"], self._handoff), now

        mine = copy_for_run(
            agent,
            tools=[*(agent.tools or []), *run.tools()],
            checkpoint=False,  # also when a crew that this agent belongs to has them on
            # It moves long tool results to files that are gone after the run, but the history is kept.
            use_better_compaction=False,
        )
        ended: LiteAgentOutput | None = None
        error: BaseException | None = None
        try:
            with self._quiet(), scoped_hooks({InterceptionPoint.PRE_MODEL_CALL: [run.before_model_call]}):
                ended = await mine.kickoff_async(
                    _GO_ON if prompt is None else prompt, response_format=response_format
                )
        except BaseException as raised:
            error = raised
        await run.close()

        outcome = Outcome(run.told, run.complete()) if run.begun else Outcome(ref, given)
        end = run.stopped or _Stop()
        if error is not None and not isinstance(error, Exception):  # a cancellation
            error._mowa_outcome = outcome  # type: ignore[attr-defined]
            raise error
        if problem := run.problem or end.problem:
            raise MowaOperatorError(problem, outcome) from (None if isinstance(error, _Stop) else error)
        if end.paused is not None:
            outcome.paused = end.paused
            return outcome
        if failed := end.error or error:
            failed._mowa_outcome = outcome  # type: ignore[attr-defined]
            raise failed

        assert ended is not None  # noqa: S101
        outcome.result = ended
        # The forced answer at `max_iter`, and a tool with `result_as_answer`, skip the hook (CW-16).
        if run.view is not None and run.turn(run.view) == Turn.WAITING:
            outcome.paused = handoff_request(run.view)
        elif outcome.history and outcome.history[-1]["role"] != "assistant":
            outcome.history.append({"role": "assistant", "content": ended.raw})
        return outcome

    def _check(self, agent: Any) -> None:
        """Refuses what cannot be done safely, before the model or the host is called (CW-4, CW-10, CW-29)."""
        if not isinstance(agent, Agent):
            raise TypeError(_ONE_AGENT.format(type(agent).__name__))
        if agent.conversational:
            raise ValueError("MO·WA: conversational agents are not supported.")
        if agent.planning_enabled:
            raise ValueError(
                "MO·WA: remove `planning` and `planning_config` from this agent. Planning calls the model "
                "without checking whether a person must act."
            )
        if agent.checkpoint:
            raise ValueError(
                "MO·WA: remove `checkpoint` from this agent. A checkpoint can tell the model to repeat a "
                "step that was recorded. Store `outcome.reference` and `outcome.history` instead."
            )
        if any(str(name).endswith(tuple(TOOLS)) for name in agent.tools_requiring_approval):
            raise ValueError(
                "MO·WA: remove the MO·WA tools from `tools_requiring_approval`. A person approves "
                "at the host."
            )
        if taken := {tool.name for tool in agent.tools or []} & set(TOOLS):
            raise ValueError(f"MO·WA: `mowa.run` adds the MO·WA tools itself. Remove {sorted(taken)}.")
        for llm in (agent.llm, *(choice.llm for choice in agent.llm_choices or [])):
            if not getattr(llm, "supports_function_calling", lambda: True)():
                raise ValueError(_NO_TOOL_CALLING)
        traced = should_enable_tracing() or is_tracing_enabled_in_context() or get_trace_session() is not None
        if traced and not self._trace_content:
            raise ValueError(_TRACED)

    @contextmanager
    def _quiet(self) -> Iterator[None]:
        """CrewAI prints payloads even with `verbose=False`, and offers to trace its first run (CW-27)."""
        console, tracing = should_suppress_console_output(), should_suppress_tracing_messages()
        set_suppress_console_output(console or not self._console)
        set_suppress_tracing_messages(tracing or not self._trace_content)
        try:
            yield
        finally:
            set_suppress_console_output(console)
            set_suppress_tracing_messages(tracing)


@dataclass(eq=False)
class _Run:
    """What one call of `Mowa.run` knows, and the check before each model call.

    CrewAI calls hooks and tools in its own threads. They hand their work to the client's event loop, so
    everything here changes on that loop only.
    """

    mowa: Mowa
    told: MowaRef | None
    given: list[Message]
    prompt: str | None
    include_start: bool
    view: CaseView | None = None
    problem: str | None = None
    news: tuple[str, MowaRef] | None = None
    begun: bool = False
    """The model was about to be called, so `messages` is the conversation to keep."""
    closed: bool = False
    stopped: _Stop | None = None
    messages: list[Message] = field(default_factory=list)
    """CrewAI's own list, which it goes on changing."""
    executor: Any = None
    claimed: set[int] = field(default_factory=set)
    answers: dict[int, str] = field(default_factory=dict)
    writes: list[asyncio.Task[str]] = field(default_factory=list)
    """These three belong to the model's current message, and count its calls from 0. At most one write."""

    def __post_init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.thread = threading.get_ident()

    def wait(self, work: Coroutine[Any, Any, T]) -> T:
        """Runs `work` on the client's event loop, from one of CrewAI's threads."""
        if threading.get_ident() == self.thread:
            work.close()
            raise RuntimeError("MO·WA: CrewAI called a tool or hook on the event loop. This would never end.")
        try:
            waiting = asyncio.run_coroutine_threadsafe(work, self.loop)
        except RuntimeError:
            work.close()
            raise
        return waiting.result()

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

    # --- the check before each model call (CW-1) ---

    def before_model_call(self, context: Any) -> None:
        """CrewAI's hook. Whatever goes wrong here must stop the run, so only `_Stop` leaves it."""
        tools = getattr(context.executor, "original_tools", None) or []
        if self.closed:
            raise _Stop()
        if not any(isinstance(tool, _Tool) and tool._mowa is self for tool in tools):
            return  # another agent or model, called by one of this agent's own tools
        try:
            self.wait(self._before_model_call(context.executor, context.messages))
        except _Stop as stop:
            self.stopped = stop
            raise
        except BaseException as error:
            self.stopped = _Stop(error=error)
            raise self.stopped from error

    async def _before_model_call(self, executor: Any, messages: list[Message]) -> None:
        if self.closed:
            raise _Stop()
        self.executor, self.messages = executor, messages
        self.claimed.clear()
        self.answers.clear()
        self.writes.clear()
        if self.problem:
            raise _Stop(problem=self.problem)
        if not executor.state.use_native_tools:  # CrewAI switches when the provider refuses tools
            raise _Stop(error=ValueError(_NO_TOOL_CALLING))
        if self.view is not None:
            await self.look("mowa_list_actions", self.view.case_id)
            if self.turn(self.view) == Turn.WAITING:
                raise _Stop(paused=handoff_request(self.view))
        if not self.begun:
            self._begin(messages)
            self.begun = True

    def _begin(self, messages: list[Message]) -> None:
        """Puts the earlier conversation before CrewAI's request, and the news after it (CW-18)."""
        system = sum(1 for m in messages if m["role"] == "system")
        request, news = messages[system:], []
        if self.news is not None:
            text, self.told = self.news
            news = [{"role": "user", "content": text}]
            if self.prompt is None and system:  # without a system message, the request holds the agent's role
                request = []
        messages[system:] = [*copy.deepcopy(self.given), *request, *news]

    # --- the tools: the only place that writes ---

    def tools(self) -> list[_Tool]:
        ended = self.view is not None and self.turn(self.view) == Turn.ENDED
        return [
            _Tool.of(self, name)
            for name, tool in TOOLS.items()
            if not (tool.writes and ended) and (name != START_TOOL or self.include_start)
        ]

    async def invoke(self, name: str, arguments: dict[str, Any]) -> str:
        if self.closed:
            return self.content(_over())
        call, readable = self._claim(name, arguments)
        if not readable:
            why = "The arguments must be one JSON object, with each name once."
            answer = await self._finish(name, refuse("INVALID_ARGUMENT", why))
        elif TOOLS[name].writes:
            answer = await self._write(name, arguments)
        else:
            answer = await self._finish(name, await self.mowa._client.call(name, arguments))
        if call is not None:
            self.answers[call] = answer
        return answer

    def _claim(self, name: str, arguments: dict[str, Any]) -> tuple[int | None, bool]:
        """Finds which call of the model's message this is, and whether its text can be trusted (CW-9).

        CrewAI doesn't say which call it is, and has already dropped repeated names.
        """
        calls = _calls(self.messages[_last_calls(self.messages)]) if self.messages else []
        mine = {
            number: _read(call["function"]["arguments"])
            for number, call in enumerate(calls)
            if number not in self.claimed and call["function"]["name"] == name
        }
        same = [number for number, read in mine.items() if read == arguments]
        unreadable = [number for number, read in mine.items() if read is None]
        # Neither: the application's own hook changed the arguments.
        found = next(iter(same or unreadable or mine), None)
        if found is not None:
            self.claimed.add(found)
        return found, found is not None and mine[found] is not None

    async def _write(self, name: str, arguments: dict[str, Any]) -> str:
        if refusal := self._refusal(arguments):
            return await self._finish(name, refusal)

        async def send() -> str:
            return await self._finish(name, await self.mowa._client.call(name, arguments))

        self.writes.append(task := asyncio.create_task(send()))
        return await task

    def _refusal(self, arguments: dict[str, Any]) -> Refused | None:
        if self.view is not None:
            if arguments.get("caseId") != self.view.case_id:  # a start names no case
                why = f"This conversation works only on case '{self.view.case_id}'."
                return refuse("INVALID_ARGUMENT", why)
            if self.turn(self.view) == Turn.ENDED:
                return refuse("STALE", "The case has ended. No more proposals are possible.")
        if self.writes:
            return refuse("STALE", "Only one proposal per message is sent. Read the case, then decide again.")
        return None

    async def _finish(self, name: str, result: Result) -> str:
        """Notes what a result means for the run. Never raises: that would lose the answer (CW-14)."""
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

    # --- the end of the run ---

    async def close(self) -> None:
        """Stops CrewAI's threads from doing more, and waits for a write on its way (CW-13, CW-14)."""
        self.closed = True
        if self.executor is not None:
            self.executor.stop_after(0)  # also before a model call that skips the hook
        if self.writes:
            await asyncio.wait(self.writes)

    def complete(self) -> list[Message]:
        """The conversation as plain messages, with an answer to every call (CW-14, CW-17)."""
        history = [
            copy.deepcopy({k: v for k, v in message.items() if k not in _NOT_KEPT})
            for message in list(self.messages)
            if message["role"] != "system"
        ]
        if not history or not _calls(history[last := _last_calls(history)]):
            return history
        end = last + 1
        while end < len(history) and history[end]["role"] == "tool":
            end += 1
        answered = {message["tool_call_id"] for message in history[last + 1 : end]}
        note = "This call was interrupted. Its result is not known."
        # Calls that CrewAI ran, but had not yet put into the conversation.
        finished = self.executor.state.finished_tool_results if self.executor else {}
        history[end:end] = [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["function"]["name"],
                "content": self.answers.get(number) or finished.get(call["id"], note),
            }
            for number, call in enumerate(_calls(history[last]))
            if call["id"] not in answered
        ]
        return history


class _Tool(BaseTool):
    """One of the core's tools. The model gets the summary only (CW-8)."""

    _mowa: Any = PrivateAttr()

    @classmethod
    def of(cls, run: _Run, name: str) -> _Tool:
        schema = copy.deepcopy(dict(TOOLS[name].input_schema))
        tool = cls(
            name=name,
            description=TOOLS[name].description,
            args_schema=create_model_from_schema(schema, model_name=name),
            cache_function=_never_cache_function,  # CrewAI looks for this very function (CW-7)
        )
        tool._mowa = run
        return tool

    def _run(self, **arguments: Any) -> str:
        run: _Run = self._mowa
        if run.closed:
            return run.content(_over())
        # CrewAI adds the optional arguments that the model left out, as None.
        return run.wait(run.invoke(self.name, {k: v for k, v in arguments.items() if v is not None}))


def _over() -> Refused:
    return refuse("STALE", "This run is over.")


def _calls(message: Message) -> list[dict[str, Any]]:
    return message.get("tool_calls") or []


def _last_calls(messages: list[Message]) -> int:
    """The index of the last message with tool calls, or -1."""
    return next((i for i in reversed(range(len(messages))) if _calls(messages[i])), -1)


def _read(text: Any) -> dict[str, Any] | None:
    """The arguments as the model wrote them, or None if they are not one JSON object with each name once."""
    try:
        read = parse_payload(text or "{}")
    except PayloadError:
        return None
    return {k: v for k, v in read.items() if v is not None}
