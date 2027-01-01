# SPEC-ADAPTER-AGENT-FRAMEWORK-01: Microsoft Agent Framework Profile (Python)

- **Version:** 1.2, 2027-01-01. Names AC-64. 1.1 corrected what happens after a restore from before a write (section 7)
- **Builds on:** [SPEC-ADAPTER-CORE-01](SPEC-ADAPTER-CORE-01.md) 1.2. Its `AC-n` rules apply in full and are not repeated here
- **Package:** `mowa-agent-framework` (Python 3.11+)
- **Tested versions:** [versions.md](../versions.md)
- **Not covered:** .NET

---

## 1. Shape

The profile gives the application one function that runs its agent on a case. The agent itself needs no change:

```python
mowa = Mowa(client, handoff)
agent = Agent(chat_client, "…", tools=[...])  # no MO·WA tools here
session = agent.create_session()

outcome = await mowa.run(agent, "…", reference, session=session)
save(outcome.reference, session.to_dict())  # both, after every run
if outcome.paused:  # a person has to act at the host
    show(outcome.paused)  # mowa.handoff/1
else:
    print(outcome.result.text)
```

`mowa.run()` calls `agent.run()` with the MO·WA tools and three pieces of the framework's *middleware*, all made for that run only:

```text
mowa.run ─► read the case ─► WAITING? return the pause, no model call
                 │
                 └─► agent.run ─► before each model call: read the case ─► model ─► tools ─┐
                                        │        ▲                                         │
                                        │        └─────────────────────────────────────────┘
                                        └─► WAITING: end the run, return the pause
```

- **MA-1.** Before every model call, a chat middleware reads the case. When `turn` is `WAITING`, it answers with an empty `ChatResponse(messages=[])` instead of calling the model. The framework treats this as a normal end: it saves the session, with the tool's answer and without an invented message. This also works with a typed `response_format`.
- **MA-2.** The check only reads. The write ran in the tool step before it, so neither stopping nor resuming repeats a write (AC-29).
- **MA-3.** The middleware MUST NOT raise to stop the run. After an exception, the turn is missing from the history and is only kept in the framework's recovery record in the session. With `require_per_service_call_history_persistence`, the last tool answer is always kept there, and the framework gives it to the model in the next run. So the application MUST store the whole session, not only its messages.
- **MA-4.** The profile MUST NOT raise `UserInputRequiredException` or return an approval request after a write. The framework's approval then **runs the tool body again**.
- **MA-5.** An agent middleware, the innermost one, also ends the run after a pause. Without it, `AgentLoopMiddleware` keeps starting new rounds, and each adds a "continue" message to the history.

## 2. Client and context

- **MA-6.** `Mowa` holds the client. The client and its credential MUST NOT be put in the session, the options or `function_invocation_kwargs`.
- **MA-7.** Everything known about one run is kept in that run's middleware, so one `Agent` and one `Mowa` can serve several cases at once. Callers that need different credentials need separate `Mowa` objects (AC-6).
- **MA-8.** The MO·WA tools exist only in a run started with `mowa.run()`. An agent called with `as_tool()` does not get them, even with `propagate_session=True`.
- **MA-9.** v1 is async and does not stream.

## 3. Tools: `summary` and `result`

- **MA-10.** Tools have the core's names, descriptions, flat parameters and JSON Schema. `mowa_start_case` is left out unless the application asks for it.
- **MA-11.** A function middleware answers the MO·WA tools itself, and the framework never runs their body. So a refusal is an ordinary answer. If the tools raised errors instead, the framework would stop offering tools after a few errors in a row.
- **MA-12.** The profile MUST check the model's own argument text strictly, with the core's payload check. It takes the text from the model's response in the chat middleware or, for a call approved in a later run, from the approval response. Invalid JSON, a value that is not an object, or a repeated name is answered as `INVALID_ARGUMENT`, and nothing is sent. Left to the framework, the last of two repeated names silently wins and the call is sent. Documentation MUST say that some model clients, such as Anthropic's and Gemini's, hand over parsed arguments, where a repeated name can no longer be seen.
- **MA-13. The model gets the `summary`, and only the `summary`,** as plain text (AC-22).
- **MA-14. The full `result` goes only to the optional `on_result` callback.** It MUST NOT be put in:
  - `additional_properties` of the tool's answer: they are saved in the session, **and handed to the model client**
  - `session.state`: it is saved
  - options, exceptions or traces
- **MA-15.** One run works on one case. A proposal for another case is refused as `INVALID_ARGUMENT`, and nothing is sent.

## 4. Several calls, failures and cancellation

The framework runs the tool calls of one message at the same time.

- **MA-16.** At most one MO·WA write is sent per model message, as in LC-11. Every other write is refused as `STALE`.
- **MA-17.** If the application's middleware runs the same call again, it gets the first answer, and nothing is sent again. Calls are told apart by the framework's own occurrence id, because two calls can have the same `call_id`.
- **MA-18.** When another tool raises `MiddlewareFailure`, or the run is cancelled or times out, the framework cancels the calls in flight. The write may already be recorded. So the profile MUST shield a write once it is started, wait for it, and hand its answer to the framework, not the cancellation. Otherwise, the framework notes for the model that the recorded write "was aborted before a result was produced".
- **MA-19.** A run that fails, is cancelled or times out may leave nothing in the session's history. So when the framework's run raises, `mowa.run()` MUST return the **old** reference, and the next run tells the model what is new (MA-22). At worst, the model reads the same step twice.

## 5. State and resume

- **MA-20.** The application stores two things after every run, also after an error: `outcome.reference` (AC-50) and the framework's own `AgentSession`. The reference is **what the model was last told**, as in OA-16.
- **MA-21.** `mowa.run()` requires a session, an `agent_framework.Agent`, and a chat client that runs the framework's tools and middleware. Otherwise the run could not pause. It passes `store=False` so that the history is kept in that session or in the application's own history provider. It MUST refuse `store=True`, a `conversation_id` or a `continuation_token`, in the run's options or the agent's, and a session with a `service_session_id`. If the model provider keeps the conversation, a pause leaves an unanswered tool call there, and **the provider refuses every later request**. OpenAI's Responses client stores by default, so documentation MUST explain this.
- **MA-22.** `mowa.run()` first reads the case. If its `expect` or `turn` differs from the reference, it adds one user message with the fresh summary, the new steps and every effect's status, as in OA-17. The message is passed as an ordinary input before the prompt, so it is saved with the history. The framework puts the answers to approved calls before it, directly after their calls.
- **MA-23.** Resuming is calling `mowa.run()` again with the stored session and reference. The prompt can be left out. It is never read as a decision: `{"approved": true}` before a real approval pauses again (AC-30).
- **MA-24.** If the case is still `WAITING`, `mowa.run()` returns the pause without calling the framework. The prompt is not saved, and the application passes it again.
- **MA-25.** `Outcome.from_error(error)` returns the reference to store. The original error is raised unchanged, except for MA-28.

## 6. End of a case, problems and limits

- **MA-26.** When `turn` is `ENDED`, the model is still called so that it can answer the user, but the write tools are hidden from it, as in LC-18. A call to a hidden tool is still answered.
- **MA-27.** The model can write text in the same message as a proposal. That text is in `outcome.result.text` when the run pauses. Documentation MUST say that it was written before the host answered, and must not be shown as an outcome.
- **MA-28.** Problems are those of LC-19: `OPERATOR` and `NEEDS_FACTS` refusals, any `UNKNOWN`, a `STUCK` or unreadable case, and an error from `on_result`. The tool still returns its answer, and the session is saved. `mowa.run()` then raises `MowaOperatorError` with the outcome. Calling `mowa.run()` again counts as the operator's decision to go on. It never sends the write again by itself.
- **MA-29.** When `max_iterations` or `max_function_calls` is reached just after a write, the framework adds its own sentence that the limit was reached. The pause is still reported.

## 7. Other framework features

| Feature | Rule in v1 |
| --- | --- |
| `approval_mode="always_require"` on the proposal | Offered as `mowa.run(..., needs_approval=True)`, a check **before** sending. Documentation MUST say that this "approve" is not a MO·WA approval (AC-31). An approval used twice, from an old copy of the session, is refused by the host as `STALE` |
| `ToolApprovalMiddleware` | Allowed. Its rules can approve a call with no person involved, so they MUST NOT be described as a human check. The pause still holds |
| Workflows (`WorkflowBuilder`) | Allowed when the application's own executor calls `mowa.run()` and waits with `ctx.request_info()`. Its answer only wakes the workflow. The session and reference MUST be in the executor's checkpoint state |
| An agent as a workflow step, or `@step` functions | Not through this profile: `mowa.run()` is not involved, so there are no MO·WA tools. Documentation MUST warn against proposing from a hand-written tool there, because both run again after a failure |
| Restoring a checkpoint from before a write | The case is read first and the model is told of the step. A proposal with the old `expect` is `STALE`. But the model is also asked again and has the new `expect`, so it can make the same proposal a second time, which the host records if the flow allows it (AC-64). Documentation MUST say to resume from the latest checkpoint, and MUST warn against going back to before a proposal whose action has run: the second effect has a new `effectId`, so a check for each effect does not stop it |
| `AgentLoopMiddleware` | Allowed (MA-5) |
| The application's own middleware | Allowed. One that replaces the empty response can invent an answer, but `mowa.run()` still reports the pause, because it knows the state from its last read or write |
| Compaction, own history providers, `require_per_service_call_history_persistence` | Allowed |
| A tool of the application with a MO·WA name | The framework refuses to start the run |
| `stream=True` | Refused before the model call |
| The framework's own MCP connection to `mowa-mcp` | Documentation MUST warn against it: it skips the pause, the `expect` check and the lost-answer check |

## 8. Tracing and logs

- **MA-30.** The framework creates traces by default, but without prompts, arguments or answers. With `ENABLE_SENSITIVE_DATA=true` or `enable_sensitive_telemetry()`, `payloadJson` is traced. `mowa.run()` MUST then stop with an error before the first model call, unless the application allows it with `Mowa(..., trace_content=True)`. The message MUST name the settings. The profile does not change them by itself.
- **MA-31.** Documentation MUST warn about hand-written tools: when `ENABLE_INSTRUMENTATION=false`, the framework writes **every tool's arguments to its debug log**. MO·WA's tools are not affected, because of MA-11.
- **MA-32.** Documentation MUST say that the session contains the payloads the model wrote (AC-50), and that a pause does not show up as an error in the trace.

## 9. Package

- **MA-33.** `mowa-agent-framework` depends on `agent-framework-core` and `mowa-adapter-core` only. The core package brings no model provider, so the application chooses its own.
- **MA-34.** The profile uses only public names, and none marked experimental. The allowed range is `>=1.29,<2`, and the tests MUST also run every week against the newest release. The framework had 21 minor or patch releases between June 30 and December 18, 2026, so a range of one minor version would soon block users.

## 10. Tests beyond the core suite

| # | Test | Rules |
| --- | --- | --- |
| M1 | Example flow end to end: propose, pause, person approves, pause for the effect, effect confirmed, final answer. Also with a typed answer | MA-1, MA-20, MA-22 |
| M2 | Resume before approval, three times: still paused, no model call, session unchanged | MA-23, MA-24 |
| M3 | Pause, new process, load session and reference from JSON, resume | MA-20 |
| M4 | The write is sent once: across pause, resume, a repeating middleware, and an approval used twice | MA-2, MA-4, MA-17 |
| M5 | Two writes in one message, also with the same `call_id`: one sent, one `STALE` | MA-16, MA-17 |
| M6 | Another tool fails before, during and after the write, both ways; also a timeout and an outside cancellation: one step recorded, and the model learns of it | MA-18, MA-19 |
| M7 | `store=True`, a `conversation_id`, a session kept by the provider: refused before the model call | MA-21 |
| M8 | **Search the session, reference, response, errors, logs and traces for a marker planted in the full result, and for facts, effect ids, effect payloads and the credential: none found. `on_result` gets the full result** | MA-6, MA-13, MA-14 |
| M9 | Content tracing on: refused before the first model call. Allowed when asked for. Off: no payload in spans or debug logs | MA-30, MA-31 |
| M10 | Invalid JSON, a list, a repeated name, another case, four times in a row: answered, nothing sent, the run goes on. A repeated name in a call that a person approved: nothing sent | MA-11, MA-12, MA-15 |
| M11 | An agent called from a tool: no MO·WA tools | MA-8 |
| M12 | One agent, three cases at once | MA-7 |
| M13 | Ended case: final answer, no write tools offered, and repeated calls to one are answered | MA-26 |
| M14 | Lost write, and an error in `on_result`: raises after the session is saved. A new run sends nothing | MA-28 |
| M15 | Both limits just after a write: the pause is reported | MA-29 |
| M16 | `AgentLoopMiddleware`, `ToolApprovalMiddleware`, compaction, a middleware that replaces the empty response, history saved for each model call | Section 7, MA-3 |
| M17 | A workflow executor: wait, early answer, resume from a checkpoint in a new process, and from one taken before the write: the old `expect` is refused, a new one is recorded as a second proposal with an effect of its own | Section 7 |
| M18 | The model fails after a write, and the application runs again with the same prompt | MA-19, MA-22 |

## 11. Quickstart must show

The example flow with its `handoffStates` and `handoffEffects`, the application starting the case, one pause and resume, storing the reference and the session, and the `effect_released` check before an action.
