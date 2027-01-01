# SPEC-ADAPTER-PYDANTIC-AI-01: Pydantic AI Profile

- **Version:** 1.1, 2027-01-01. Says what happens when an older saved state is used (AC-64)
- **Builds on:** [SPEC-ADAPTER-CORE-01](SPEC-ADAPTER-CORE-01.md) 1.2. Its `AC-n` rules apply in full and are not repeated here
- **Package:** `mowa-pydantic-ai` (Python 3.11+)
- **Tested versions:** [versions.md](../versions.md)

---

## 1. Shape

The profile gives the application one function that runs its agent on a case. The agent itself needs no change:

```python
mowa = Mowa(client, handoff)
agent = Agent("…", tools=[...])  # no MO·WA tools here

outcome = await mowa.run(agent, "…", reference, message_history=history)
if outcome.paused:  # a person has to act at the host
    show(outcome.paused)  # mowa.handoff/1
else:
    print(outcome.result.output)
save(outcome.reference, outcome.history)  # pass both to the next run
```

`mowa.run()` calls `agent.run()` and adds one *capability*, Pydantic AI's kind of middleware, made for that run only. The capability brings the MO·WA tools and the check before each model call:

```text
mowa.run ─► read the case ─► WAITING? return the pause, no model call
                 │
                 └─► agent.run ─► before each model call: read the case ─► model ─► tools ─┐
                                        │        ▲                                         │
                                        │        └─────────────────────────────────────────┘
                                        └─► WAITING: stop the run, return the pause
```

- **PA-1.** Before every model call, the capability reads the case in the hook `before_model_request`. When `turn` is `WAITING`, it stops the run there by raising an exception, which `mowa.run()` catches and returns as `outcome.paused`. The application never sees that exception.
- **PA-2.** The hook only reads. The write ran in the tool step before it, so neither stopping nor resuming repeats a write (AC-29).
- **PA-3.** The profile MUST NOT raise `ApprovalRequired` or `CallDeferred` after a write:
  - After `ApprovalRequired`, the framework's approval **runs the tool body again**. If the tool reads a fresh `expect`, the step is recorded twice. If it repeats the old `expect`, the second write is refused as `STALE`, and the model is told that its recorded step failed.
  - An application that uses `HandleDeferredToolCalls` can give that approval by itself within the same run, so nothing pauses.
  - After `CallDeferred`, whatever text the application supplies becomes the tool's answer, and the model never sees the host's.
  - Both need `DeferredToolRequests` in the agent's `output_type`. `CallDeferred` was tested without it and ended the run with an error after the write was recorded.
- **PA-4.** The profile MUST NOT end the run with an invented model response (`SkipModelRequest`) or from `wrap_node_run`. The first puts words in the conversation that the model never wrote, and fails when the agent has a typed `output_type`. The second loses the tool's answer from the conversation.

## 2. Client and context

- **PA-5.** `Mowa` holds the client. The client and its credential MUST NOT be put in `deps`, which belongs to the application.
- **PA-6.** Everything known about one run is kept in that run's capability, so one `Agent` and one `Mowa` can serve several cases at once. Callers that need different credentials need separate clients, and so separate `Mowa` objects (AC-6).
- **PA-7.** v1 is async only. There is no `run_sync`.
- **PA-8.** The MO·WA tools exist only in a run started with `mowa.run()`. Another agent called from a tool does not get them, so it cannot carry on while a person must act.

## 3. Tools: `summary` and `result`

- **PA-9.** Tools have the core's names, descriptions, flat parameters and JSON Schema. `mowa_start_case` is left out unless the application asks for it.
- **PA-10.** The profile MUST check the model's own argument text strictly, in the hook `before_tool_validate`. Invalid JSON, a value that is not an object, or a repeated name is answered as `INVALID_ARGUMENT`, and nothing is sent. Left to the framework:
  - for a repeated name, the last value silently wins and the call is sent
  - a list ends the run with a `TypeError`
  - a second invalid call in a row ends the run, because of the default limit of one retry
- **PA-11. The model gets the `summary`, and only the `summary`.** The tool returns it as plain text (AC-22).
- **PA-12. The full `result` goes only to the optional `on_result` callback.** It MUST NOT be put in:
  - `ToolReturn.metadata`: the model does not see it, but it **is saved in the message history**
  - `deps`, the run's `metadata`, events, exceptions or traces
- **PA-13.** The profile MUST NOT raise `ModelRetry` or return a `ToolReturn`. A refusal is an ordinary answer and uses up no retry.
- **PA-14.** One run works on one case. A proposal for another case is refused as `INVALID_ARGUMENT`, and nothing is sent.

## 4. Several calls in one message

Pydantic AI runs the tool calls of one message at the same time.

- **PA-15.** At most one MO·WA write is sent per model message, as in LC-11. Every other write is refused as `STALE`.
- **PA-16.** If another capability runs the same tool call again, it gets the first call's answer. Nothing is sent again.
- **PA-17.** When another tool fails or the run is cancelled, the framework cancels the calls in flight. The write may already be recorded. So the profile MUST shield a write once it is started, and MUST wait for it before `mowa.run()` ends in any way.
- **PA-18.** The profile then completes the conversation: the write gets the host's answer, and every other open call gets a note that it was interrupted. A call from an earlier run that still waits for the framework's approval stays open, unless a call of the same message was answered or sent in this run. Without this, the framework tells the model that the recorded write was interrupted.
- **PA-19.** An output tool can stand in the same message as a write. With the default `end_strategy="graceful"`, and with `"exhaustive"`, the write is sent and the run ends with that output, without another model call. So `mowa.run()` MUST check for a pause at the end too. `outcome.paused` and `outcome.result` are then both set. Documentation MUST say that this output was written before the host answered, and must not be used while `paused` is set.
- **PA-20.** With `end_strategy="early"`, the write is not sent, and the model's output can claim a step that does not exist. Documentation MUST advise against it.

## 5. State and resume

- **PA-21.** The application stores two things between runs: `outcome.reference` (AC-50) and `outcome.history`, the framework's own messages. The reference is **what the model was last told**, as in OA-16. An older reference and conversation let the model make the same proposal again, although it is told of the first (AC-64).
- **PA-22.** `mowa.run()` first reads the case. If its `expect` or `turn` differs from the reference, it adds one user message with the fresh summary, the new steps and every effect's status, as in OA-17. If the application also passes `deferred_tool_results`, the message MUST come after the answers they produce, just before the model call: model providers refuse a message between a tool call and its answer.
- **PA-23.** Resuming is calling `mowa.run()` again with the stored history and reference. The prompt can be left out. It is never read as a decision: `{"approved": true}` before a real approval pauses again (AC-30).
- **PA-24.** If the case is still `WAITING`, `mowa.run()` returns the pause without calling the framework. The prompt is not saved, and the application passes it again. Otherwise every early resume would add another prompt to the history.
- **PA-25.** v1 takes `message_history`, and refuses `conversation=`. An application with a `ConversationStore` passes the loaded messages and saves `outcome.history`.
- **PA-26.** When `mowa.run()` raises, the conversation so far must not be lost. `Outcome.from_error(error)` returns the reference and the history, or nothing if the run had not begun. It also works for a timeout or a cancellation. The original error is raised unchanged, except for PA-28.

## 6. End of a case, problems and limits

- **PA-27.** When `turn` is `ENDED`, the model is still called so that it can answer the user, but the write tools are hidden from it, as in LC-18. They MUST be hidden in `before_model_request`, not with `prepare_tools`: with the latter, a model that calls a hidden tool twice ends the run with an error.
- **PA-28.** Problems are those of LC-19: `OPERATOR` and `NEEDS_FACTS` refusals, any `UNKNOWN`, a `STUCK` or unreadable case, and an error from `on_result`. The tool still returns its answer. `mowa.run()` raises `MowaOperatorError` before the next model call, or at the end of the run if there is none. Its `outcome` holds the reference and the history.
- **PA-29.** Calling `mowa.run()` again counts as the operator's decision to go on. It reads the case first, and never sends the write again by itself.
- **PA-30.** If a usage limit is reached just after a write, the framework raises `UsageLimitExceeded`. The profile lets that through. The next `mowa.run()` finds the case waiting and returns the pause.

## 7. Other framework features

| Feature | Rule in v1 |
| --- | --- |
| `requires_approval` on the proposal | Offered as `mowa.run(..., needs_approval=True)`, a check **before** sending. Documentation MUST say that this "approve" is not a MO·WA approval (AC-31), and that `ToolApproved(override_args=…)` changes what is proposed |
| `requires_approval` on another tool | Allowed. `outcome.result.output` can then be a `DeferredToolRequests` while `outcome.paused` is set. Its answers go into the next run that is not paused, and the message of PA-22 follows them |
| An agent called from a tool | Allowed. It has no MO·WA tools (PA-8) |
| The application's own capabilities | Allowed. One that swallows the stop makes the framework return an invented answer, but `mowa.run()` still reports the pause (PA-19) |
| A tool of the application with a MO·WA name | The framework refuses to start the run |
| `event_stream_handler` | Allowed |
| `run_stream`, `run_stream_events`, `iter` | Not in v1. The pause itself also works there |
| The framework's own MCP connection to `mowa-mcp` | Documentation MUST warn against it: it skips the pause, the `expect` check and the lost-answer check |
| Durable execution (Temporal, DBOS, Prefect) | Refused before the model call. Such engines run code again after a failure |
| Realtime sessions, `compact=`, `run_sync` | Not supported |

## 8. Tracing

- **PA-31.** Pydantic AI traces only when the application turns that on. It then includes tool arguments by default, so `payloadJson` too. If content tracing is on, `mowa.run()` MUST stop with a `UserError` before the first model call, unless the application allows it with `Mowa(..., trace_content=True)`. The message MUST name the exact settings: `InstrumentationSettings(include_content=False)` and `logfire.instrument_pydantic_ai(include_content=False)`. The profile MUST check this in the hook `for_run`, before the framework opens a span: that span can hold the earlier conversation, payloads included. It does not change the application's tracing settings by itself.
- **PA-32.** Documentation MUST say that without content the names and timing of the calls are still traced, and that a pause shows up as an error in the trace.
- **PA-33.** Documentation MUST say that the history contains the payloads the model wrote (AC-50).

## 9. Package

- **PA-34.** `mowa-pydantic-ai` depends on `pydantic-ai-slim` and `mowa-adapter-core` only. The slim package brings no model provider, so the application chooses its own.
- **PA-35.** The profile uses only public names. The allowed range is `>=2.85,<3`. Pydantic AI ships a new minor version every few days, 14 between November 19 and December 28, 2026, so a range of one minor version would soon block users. Its version policy promises no intentional breaking changes in minor releases. The tests MUST also run every week against the newest release.

## 10. Tests beyond the core suite

| # | Test | Rules |
| --- | --- | --- |
| P1 | Example flow end to end: propose, pause, person approves, pause for the effect, effect confirmed, final answer | PA-1, PA-21, PA-22 |
| P2 | Resume before approval, three times: still paused, no model call, history unchanged | PA-23, PA-24 |
| P3 | Pause, new process, load history and reference from JSON, resume. From the state of before a proposal: the model is told, and a second proposal is recorded | PA-21, AC-64 |
| P4 | The tool body runs once per call: across pause, resume and `HandleDeferredToolCalls`, and when a capability repeats the call | PA-2, PA-3, PA-16 |
| P5 | Two writes in one message: one sent, one `STALE` | PA-15 |
| P6 | Another tool fails before, during and after the write; also a timeout and an outside cancellation: one step recorded, and the model reads the host's answer | PA-17, PA-18, PA-26 |
| P7 | An output tool beside the write, with all three strategies, and a typed output | PA-4, PA-19, PA-20 |
| P8 | **Search the history, reference, events, errors and traces for a marker planted in the full result, and for facts, effect ids, effect payloads and the credential: none found. `on_result` gets the full result** | PA-5, PA-11, PA-12 |
| P9 | Content tracing on: refused before the first model call. Allowed when asked for. Off: no payload in the spans. The refusal itself traces no payload of the earlier conversation | PA-31 |
| P10 | Invalid JSON, a list, a repeated name, another case, three times in a row: answered, nothing sent, the run goes on | PA-10, PA-13, PA-14 |
| P11 | An agent called from a tool: no MO·WA tools | PA-8 |
| P12 | One agent, three cases at once: each run pauses on its own case | PA-6 |
| P13 | Ended case: final answer, no write tools offered, and repeated calls to one are answered | PA-27 |
| P14 | Lost write: raises after the answer is saved. A new run sends nothing | PA-28, PA-29 |
| P15 | Usage limit just after a write: the next run returns the pause | PA-30 |
| P16 | The framework's approval before sending: approved, denied, and with changed arguments | Section 7 |
| P17 | A capability that swallows the stop: still reported as paused | Section 7 |

## 11. Quickstart must show

The example flow with its `handoffStates` and `handoffEffects`, the application starting the case, one pause and resume, storing the reference and the history, and the `effect_released` check before an action.
