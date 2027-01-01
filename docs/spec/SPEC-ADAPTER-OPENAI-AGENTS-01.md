# SPEC-ADAPTER-OPENAI-AGENTS-01: OpenAI Agents SDK Profile

- **Version:** 1.1, 2027-01-01. Says what happens when an older saved state is used (AC-64)
- **Builds on:** [SPEC-ADAPTER-CORE-01](SPEC-ADAPTER-CORE-01.md) 1.2. Its `AC-n` rules apply in full and are not repeated here
- **Package:** `mowa-openai-agents` (Python 3.11+)
- **Tested versions:** [versions.md](../versions.md)

---

## 1. Shape

The profile gives the application MO·WA tools for its agents, and a function that runs them:

```python
mowa = Mowa(client, handoff)
agent = Agent(name="…", tools=[*mowa.tools(), ...])

outcome = await mowa.run(agent, "…", reference, session=session)
if outcome.paused:  # a person has to act at the host
    show(outcome.paused)  # mowa.handoff/1
else:
    print(outcome.result.final_output)
save(outcome.reference)  # pass it to the next run
```

`mowa.run()` calls the SDK's own `Runner.run()`:

```text
mowa.run ─► read the case ─► WAITING? return the pause, no model call
                 │
                 └─► Runner.run ─► before each model call: read the case ─► model ─► tools ─┐
                                        │        ▲                                          │
                                        │        └──────────────────────────────────────────┘
                                        └─► WAITING: stop the run, return the pause
```

- **OA-1.** Before every model call, for every agent in the run, the profile reads the case. It does this in the SDK's run hook `on_llm_start`. When `turn` is `WAITING`, it stops the run there by raising an exception, which `mowa.run()` catches and returns as `outcome.paused`. The application never sees that exception.
- **OA-2.** The hook only reads. The write runs in the SDK's tool step before it, so stopping never repeats a write (AC-29).
- **OA-3.** The profile MUST NOT pause with `tool_use_behavior` or with `needs_approval`:
  - `tool_use_behavior` loses to a handoff in the same model message: the next agent's model was called while a person had to act. It also sends the pause through the application's output guardrails.
  - `needs_approval` stops a call **before** it is sent. MO·WA needs a pause **after** the step is recorded (section 7).

## 2. Client and context

- **OA-4.** `Mowa` holds the client. The client and its credential MUST NOT be put in the SDK's `context`, because saving a `RunState` can write the context out.
- **OA-5.** The profile keeps the data of one run separate from every other run, so one `Agent` and one `Mowa` can serve several cases at once. Callers that need different credentials need separate clients, and so separate `Mowa` objects (AC-6).
- **OA-6.** v1 is async only. There is no `run_sync`.
- **OA-7.** A MO·WA tool called outside `mowa.run()`, for example through `Runner.run()`, or in a run of another `Mowa`, MUST send nothing and raise the SDK's `UserError`. Nothing would pause there, and only the developer can fix it.

## 3. Tools

- **OA-8.** Tools are `FunctionTool`s with the core's names, descriptions, flat parameters and JSON Schema. `strict_json_schema` is off, because the SDK's strict mode does not allow the optional parameters. `mowa_start_case` is left out unless the application asks for it: the application normally starts the case and passes its reference in.
- **OA-9.** The SDK hands over the arguments as the model wrote them. The profile MUST check that text strictly: invalid JSON or a repeated argument name is answered as `INVALID_ARGUMENT`, and nothing is sent. Left to the SDK, an error here ends the run.
- **OA-10.** The tool output is the summary (AC-22). The full result goes only to an optional `on_result` callback.
- **OA-11.** One run works on one case. A proposal for another case is refused as `INVALID_ARGUMENT`, and nothing is sent.

## 4. Several calls in one message

The SDK runs the tool calls of one message at the same time.

- **OA-12.** At most one MO·WA write is sent per model message, as in LC-11. Every other write is refused as `STALE`.
- **OA-13.** When one of the application's tools raises an error that the SDK does not turn into an answer, the SDK cancels the other calls in that message. A cancelled write may already be recorded. So the profile MUST shield a write from cancellation once it is started, and MUST wait for it before `mowa.run()` ends, whether it returns, raises or is itself cancelled. If that write turns out to be a problem (OA-22), `mowa.run()` raises that problem, with the tool's error as its cause.
- **OA-14.** The conversation can still lack the call and its answer in that case. The next run tells the model about the step, by OA-17.
- **OA-15.** Documentation MUST say that the application's tools in the same message can run before, during or after the write. An action that depends on the step belongs behind `effect_released` (AC-32).

## 5. State and resume

- **OA-16.** The application stores the reference of AC-50 between runs, and passes it to the next one. `outcome.reference` is **what the model was last told**, which can be older than the case: a pause, a refusal or a list of moves does not advance it, because none of them tells the model which steps were taken. `outcome.paused` holds the current state. The conversation is stored separately, either in an SDK `Session` or as the list in `outcome.history`. When `mowa.run()` raises, the application keeps the reference it already had, or takes the one in `MowaOperatorError.outcome`. An older reference and conversation let the model make the same proposal again, although it is told of the first (AC-64).
- **OA-17.** `mowa.run()` first reads the case. If its `expect` or `turn` differs from the reference, it adds one user message with the fresh summary, only the steps that are new, and every effect's status. An effect can be confirmed or rejected without a new step. The message says that it is information from the host.
- **OA-18.** Resuming is calling `mowa.run()` again with the same agent, conversation and reference. With a session, the input can be an empty list, because the news of OA-17 is then the input. The input is never read as a decision: `{"approved": true}` before a real approval pauses again (AC-30).
- **OA-19.** If the case is still `WAITING`, `mowa.run()` returns the pause without calling the SDK. The input is then not saved, and the application passes it again when it resumes. Otherwise every early resume would add another copy to the session.
- **OA-20.** v1 has no `conversation_id`, `previous_response_id` or `auto_previous_response_id`, and refuses a `RunState` that uses one. With these, OpenAI's server keeps the conversation, and a run that stops after a tool call may leave the server without the tool's answer.

## 6. End of a case, problems and limits

- **OA-21.** When `turn` is `ENDED`, the model is still called so that it can answer the user, but the write tools are withdrawn, as in LC-18. If the model calls one anyway, it MUST get an answer and nothing is sent. By default the SDK ends the run with an error there, so the profile sets `tool_not_found_behavior="return_error_to_model"`.
- **OA-22.** Problems are those of LC-19: `OPERATOR` and `NEEDS_FACTS` refusals, any `UNKNOWN`, a `STUCK` or unreadable case, and an error from `on_result`. The tool still returns its answer, so that the SDK saves it. `mowa.run()` raises `MowaOperatorError` before the next model call, or at the end of the run if there is none. Its `outcome` holds the reference and the conversation.
- **OA-23.** Calling `mowa.run()` again counts as the operator's decision to go on. It reads the case first, so a step that was recorded after all is shown to the model or pauses the run. It is never sent again by the profile.
- **OA-24.** If the SDK's turn limit is reached just after a write, the SDK raises `MaxTurnsExceeded`. The profile lets that through. The next `mowa.run()` finds the case waiting and returns the pause.

## 7. Other SDK features

| Feature | Rule in v1 |
| --- | --- |
| Handoffs between agents | Allowed. The pause also holds when the handoff is in the same message as the write |
| `needs_approval` on a MO·WA tool | Allowed as a check **before** sending. Documentation MUST say that this "approve" is not a MO·WA approval (AC-31): the case still waits for a person at the host |
| `needs_approval` on another tool | Allowed. `outcome.result.interruptions` can then be set together with `outcome.paused`, and is answered first. A run from a `RunState` can neither return early (OA-19) nor take the message of OA-17, so its news waits for the next run. The hook still pauses it |
| An agent used as a tool (`as_tool`) | MO·WA tools in the inner agent send nothing, and the run ends with `MowaOperatorError`. The hooks do not reach that agent, so it would carry on while a person had to act. Use a handoff instead |
| The application's own `RunHooks` | Passed on to the application, after the profile's own check |
| The SDK's own MCP connection to `mowa-mcp` | Documentation MUST warn against it: it skips the pause, the `expect` check and the lost-answer check |
| `stop_on_first_tool` and similar | Allowed. The run ends without another model call, so `mowa.run()` checks for a pause or a problem at the end too |
| Streaming | Not in v1 |
| Realtime, voice, sandbox agents | Not supported |

## 8. Tracing

- **OA-25.** The SDK traces by default and includes tool inputs, so `payloadJson` too. With an `OPENAI_API_KEY` set, it sends the traces to OpenAI. `mowa.run()` MUST therefore turn `trace_include_sensitive_data` off unless the application turns it on with `Mowa(..., trace_sensitive_data=True)`. The SDK has no such switch per tool, so this also hides the data of the application's own tools and of the model calls in that run.
- **OA-26.** Documentation MUST say that the names and timing of the calls are still traced, that a pause shows up as an error in the trace, and how to turn tracing off completely.
- **OA-27.** Documentation MUST say that a session and a saved `RunState` contain the payloads the model wrote (AC-50).

## 9. Package

- **OA-28.** `mowa-openai-agents` depends on `openai-agents` and `mowa-adapter-core` only. It MUST NOT depend on LangChain or LangGraph. The parts that every profile needs are in `mowa_adapter_core.profile`, from `mowa-adapter-core` 0.2.0.
- **OA-29.** The SDK changes quickly: seven minor versions between October 15 and December 24, 2026. The allowed range starts as `>=0.30.0,<0.31`, and widens only after the tests have passed on a newer version.

## 10. Tests beyond the core suite

| # | Test | Rules |
| --- | --- | --- |
| O1 | Example flow end to end, with a session and with a list: propose, pause, person approves, resume, effect confirmed, final answer. Two writes, and the model is told of the approval although it paused twice | OA-1, OA-16, OA-17 |
| O2 | Resume before approval, three times: still paused, no model call, nothing added to the session | OA-18, OA-19 |
| O3 | Pause, new process, load the session and the reference, resume. From the state of before a proposal: the model is told, and a second proposal is recorded | OA-16, AC-64 |
| O4 | Handoff in the same message as the write: paused, the next agent's model is not called | OA-1, OA-3 |
| O5 | Two writes in one message: one sent, one `STALE` | OA-12 |
| O6 | Another tool fails before, during and after the write, also when the write's answer is lost: one step recorded, and the next run tells the model | OA-13, OA-14, OA-17 |
| O7 | Lost write: raises after the answer is saved. A new run sends nothing | OA-22, OA-23 |
| O8 | `needs_approval` on the proposal and beside it, through a saved `RunState`: one write, and the case still waits for the host | OA-3, section 7 |
| O9 | Inner agent, and `Runner.run()` directly: refused, nothing sent | OA-7, section 7 |
| O10 | One agent, two cases at once: each run pauses on its own case | OA-5 |
| O11 | Ended case: final answer, no write tools offered, and a call to one is answered | OA-21 |
| O12 | Turn limit just after a write: the next run returns the pause | OA-24 |
| O13 | Invalid JSON, a repeated argument name, another case: refused, nothing sent | OA-9, OA-11 |
| O14 | Search the sessions, saved states and trace spans for the credential, facts, effect ids and effect payloads: none found. The payload is not in the spans by default | OA-4, OA-10, OA-25 |
| O15 | Server-kept conversations: refused before anything is sent | OA-20 |
| O16 | The application's own hooks are still called | Section 7 |

## 11. Quickstart must show

The example flow with its `handoffStates` and `handoffEffects`, the application starting the case, a session, one pause and resume, storing the reference, and the `effect_released` check before an action.
