# SPEC-ADAPTER-LANGCHAIN-01: LangChain Profile

- **Version:** 1.1, 2027-01-01. Corrects LC-22
- **Builds on:** [SPEC-ADAPTER-CORE-01](SPEC-ADAPTER-CORE-01.md) 1.2. Its `AC-n` rules apply in full and are not repeated here
- **Related:** [SPEC-ADAPTER-LANGGRAPH-01](SPEC-ADAPTER-LANGGRAPH-01.md) 1.0, for applications that build their own graph
- **Package:** `mowa-langchain` (Python 3.11+)
- **Tested versions:** [versions.md](../versions.md)

---

## 1. Shape

The profile is one middleware for LangChain's `create_agent`:

```python
agent = create_agent(
    model,
    tools=[...],  # the application's own tools
    middleware=[MowaMiddleware(client, handoff)],  # brings the MO·WA tools with it
    checkpointer=checkpointer,
)
await agent.ainvoke({"messages": [...], "mowa": reference}, config)
```

```text
START ─► before_agent ─► before_model ─► model ─┬─► tools ─► before_model …
         clears an old     reads the case        └─► END
         problem           pauses, or raises
```

| Hook | Does | Writes to the host? |
| --- | --- | --- |
| `before_agent` | Clears a problem left by an earlier run | No |
| `before_model` | Raises a saved problem. Otherwise reads the case, and pauses with `interrupt()` | **Never** |
| `wrap_model_call` | Withdraws the write tools once the case has ended | No |
| `wrap_tool_call` | Runs the MO·WA tool, and saves the new reference or the problem | Through the tool |

- **LC-1.** The write runs in LangChain's tool step and the pause in `before_model`. They are separate graph nodes, so the write's answer is saved before the run pauses, and a resume repeats only the read (AC-29).
- **LC-2.** The write MUST be sent by the tool itself, called through LangChain's own handler. It MUST NOT be sent from `after_model`. LangChain's approval middleware keeps a person's edit outside the model's message and applies it only in the tool step. A write sent from `after_model` would ignore the edit and record the original call.
- **LC-3.** The profile MUST behave the same wherever `MowaMiddleware` stands in the middleware list. In particular, its checks on a call apply to the arguments that are actually sent, after any edit.

## 2. Client, sync and checkpointer

- **LC-4.** The middleware holds the client. The client MUST NOT be put in state, in `config`, or in LangChain's runtime context.
- **LC-5.** v1 is async only. `agent.invoke()` fails before anything is sent.
- **LC-6.** Documentation MUST say that a checkpointer is required. Without one the write is recorded and the run still stops at the pause, but it cannot be resumed.

## 3. Tools

- **LC-7.** The tools have the names, descriptions, flat parameters and JSON Schema of LG-6. `mowa_start_case` is left out unless the application asks for it. The application normally starts the case and passes its reference in, for the reason given in LG-9.
- **LC-8.** The tool message holds the summary, and its `artifact` only the reference of AC-50. The full result goes to an optional `on_result` callback.
- **LC-9.** The profile MUST take its state from the result it holds in memory, never by parsing the tool message. Other middleware may change that text: the approval middleware puts a notice in front of it after an edit.
- **LC-10.** One run works on one case, as in LG-8. A proposal for another case is refused as `INVALID_ARGUMENT`, and nothing is sent.

## 4. Several calls in one message

LangChain runs the tool calls of one model message at the same time, so their order is not guaranteed.

- **LC-11.** At most one MO·WA write is sent per model message: the first `mowa_propose` or `mowa_start_case` that has not been answered yet. Every other write is refused as `STALE`, which tells the model to read the case and decide again (AC-35). If a person turns a call of another tool into a write, that write is sent only when the message held no other.
- **LC-12.** A call that a person has rejected counts as answered, so the next write in the message may be sent.
- **LC-13.** MO·WA reads and the application's own tools are not limited by this rule. Documentation MUST say that the application's tools in the same message can run before, during or after the write. An action that depends on the step belongs behind `effect_released` (AC-32).

## 5. State

```python
class MowaAgentState(AgentState):
    mowa: NotRequired[Annotated[MowaRef | None, newer]]
    mowa_problem: NotRequired[Annotated[str | None, last]]
```

- **LC-14.** `newer` keeps the higher `version` of the same case, because parallel calls update state together. `None` or another case replaces the reference as a whole, and only the application sends those. `mowa_problem` is private to the middleware: it is not part of the agent's input or output. `mowa_problem` holds only the summary the model would have seen.
- **LC-15.** The case is found through state, not through the messages. LangChain's summarisation middleware removes old messages. When it removes the newest `expect`, the model's next proposal is refused as `STALE` with the current view, and the model has to propose once more.

## 6. Pause, resume and the end of a case

- **LC-16.** Before every model call, the profile reads the case. When `turn` is `WAITING`, it calls `interrupt()` with `mowa.handoff/1`.
- **LC-17.** Resume, the wake-up value and the message with the news are those of LG-13 to LG-16. The resume value is ignored, so `{"approved": true}` before a real approval pauses again.
- **LC-18.** When `turn` is `ENDED`, the model is still called so that it can answer the user, but without `mowa_propose` and `mowa_start_case`. The LangGraph profile ends the run instead. The difference is deliberate: users of `create_agent` expect a final answer.

## 7. Problems and retries

- **LC-19.** A problem is a refusal of category `OPERATOR` or `NEEDS_FACTS`, any `UNKNOWN`, a `STUCK` or unreadable case, or an error raised by `on_result`. What happens in the tool step is saved in `mowa_problem`, and the next `before_model` raises `MowaOperatorError`. What `before_model` finds itself is raised at once. For an error raised by `on_result`, the message names only its type. There is no operator node in `create_agent`.
- **LC-20.** The tool step MUST NOT raise for any of these. An error there would lose the answer, and `ToolRetryMiddleware` would run the write again.
- **LC-21.** Running the agent again without new input raises the same problem and sends nothing. New input counts as the operator's decision to go on, and clears it.
- **LC-22.** If the process stops after the write but before LangChain saves it, the re-run sends the call with its original `expect`, and the host answers `STALE` (AC-45). Replaying an older checkpoint does the same. LangChain saves checkpoints in the background by default, so the model's last message can be lost too. The model is then asked again. In each of these cases, only a call with the old `expect` is refused. The model then has the new one and can propose the same again (AC-64). `STALE` does not tell it which steps were taken, so it may not know of an earlier proposal or its rejection.

## 8. Other middleware

| Middleware | Rule |
| --- | --- |
| `HumanInTheLoopMiddleware` | Allowed, in both of its modes. It is a check **before** the proposal is sent. Documentation MUST say that its "approve" is not a MO·WA approval (AC-31): the case still waits for a person at the host |
| `ToolRetryMiddleware` | Harmless because of LC-20, but documentation SHOULD advise naming only the application's own tools in it |
| `SummarizationMiddleware` | Allowed |
| `LLMToolEmulator` | MUST NOT cover MO·WA tools: it invents their answers |
| Anything that caches tool results | MUST NOT cover MO·WA tools: an old answer would hide the current state |

- **LC-23.** `mowa_tools()` from `mowa-langgraph` still works in an agent without the middleware, but nothing pauses there (LG-10). Documentation MUST point to `MowaMiddleware` first.

## 9. Tracing

- **LC-24.** LangSmith records tool inputs, including `payloadJson`. The quickstart MUST show how to hide inputs and outputs. The profile SHOULD also set the middleware's own `trace_policy`, so that its hooks do not record the state.

## 10. Package

- **LC-25.** `mowa-langchain` depends on `langchain`, `mowa-adapter-core` and `mowa-langgraph`. It reuses the reference, `RECHECK`, `MowaOperatorError`, and the building blocks in `mowa_langgraph.profile`, which are public from `mowa-langgraph` 0.2.0.
- **LC-26.** LangChain's middleware interface is young. The allowed `langchain` range starts as `>=1.7.1,<1.8`, and widens only after the tests have passed on a newer version.

## 11. Tests beyond the core suite

| # | Test | Rules |
| --- | --- | --- |
| C1 | Example flow end to end: propose, pause, person approves, resume, effect confirmed, final answer. One write | LC-1, LC-16 |
| C2 | Resume before approval, three times: still paused, one step recorded | LC-17 |
| C3 | Pause, new process, load from a persistent checkpointer, resume | LC-1, LC-6 |
| C4 | Two writes in one message: one sent, one refused as `STALE`. With the first rejected, the second is sent | LC-11, LC-12 |
| C5 | Approval middleware: approve, edit, reject, an edit to another case, and an edit that turns another tool's call into a proposal. Both modes, both list positions | LC-2, LC-3, LC-9, LC-10 |
| C6 | Lost write: raises after the answer is saved. Two re-runs send nothing | LC-19 to LC-21 |
| C7 | `ToolRetryMiddleware` with a failing `on_result`, both list positions: one write | LC-20 |
| C8 | Crash after the write, and time travel to before it or to before the model's message: the old call is `STALE`, a new one with the new `expect` is recorded | LC-22, AC-64 |
| C9 | Summarisation in both list positions: the case stays bound and the run pauses | LC-15 |
| C10 | Search every checkpoint for the credential, facts and effect payloads: none found | LC-4, LC-8 |
| C11 | Ended case: a final answer, no write tools offered | LC-18 |
| C12 | `invoke()` fails, and nothing is sent | LC-5 |

## 12. Quickstart must show

The example flow with its `handoffStates` and `handoffEffects`, the application starting the case, a checkpointer, one pause and resume, and the `effect_released` check before an action.
