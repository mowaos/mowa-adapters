# SPEC-ADAPTER-CREWAI-01: CrewAI Profile

- **Version:** 1.1, 2027-01-01. Says what happens when an older saved state is used (AC-64)
- **Builds on:** [SPEC-ADAPTER-CORE-01](SPEC-ADAPTER-CORE-01.md) 1.2. Its `AC-n` rules apply in full and are not repeated here
- **Package:** `mowa-crewai` (Python 3.11 to 3.13; CrewAI does not support 3.14)
- **Tested versions:** [versions.md](../versions.md)

---

## 1. What CrewAI can and cannot do safely

| Started as | Pause without repeating a write | Resume with the model knowing what was recorded |
| --- | --- | --- |
| One agent, through `mowa.run()` (this spec) | Yes | Yes |
| A `Crew` | Yes, with the check of CW-1 | **No** |

**A `Crew` cannot resume a MO·WA pause safely by itself:**

- Started again, it runs its finished tasks again, and the agent does not know what it proposed before.
- Restored from a checkpoint, it skips the finished tasks, but the interrupted task starts with an empty conversation. CrewAI restores a half-finished conversation only for a standalone agent.
- After an error, a crew's agent starts its task again, by default up to twice, also with an empty conversation. A model that reads the case first then records the step a second time.

So v1 runs **one agent** on a case. Crews can work before and after it, for example in the other steps of a CrewAI `Flow`.

## 2. Shape

```python
mowa = Mowa(client, handoff)
agent = Agent(role="…", goal="…", backstory="…", llm=llm)  # no MO·WA tools here

outcome = await mowa.run(agent, "…", reference, history=history)
if outcome.paused:  # a person has to act at the host
    show(outcome.paused)  # mowa.handoff/1
else:
    print(outcome.result.raw)
save(outcome.reference, outcome.history)  # pass both to the next run
```

- **CW-1.** `mowa.run()` calls `agent.kickoff_async()` with a hook for `PRE_MODEL_CALL`, registered with `scoped_hooks` for that run only. The hook acts only for this run's agent, not for other agents or models that the agent's own tools call. It reads the case. When `turn` is `WAITING`, it raises a subclass of `HookAborted`, which `mowa.run()` catches and returns as `outcome.paused`.
- **CW-2.** The stop MUST be a `HookAborted`. CrewAI swallows every other exception from a hook and calls the model anyway, so the hook MUST turn every failure of its own into such a stop. Its text says nothing about the case, because CrewAI's events carry it. Returning `False` makes a crew's agent try again.
- **CW-3.** The run works on a copy of the agent that holds the MO·WA tools. The application's agent is not changed, and one agent can serve several cases at once. An agent that already has a tool with one of these names is refused.
- **CW-4.** `mowa.run()` MUST accept only an `Agent`. A `Crew`, a `Task` or a `Flow` is refused with an error that points to section 7.
- **CW-5.** v1 is async only. Tools and hooks run in CrewAI's worker threads and hand their host calls to the client's event loop.

## 3. Tools

- **CW-6.** Tools have the core's names, descriptions and flat parameters. `mowa_start_case` is left out unless the application asks for it.
- **CW-7. Caching.** Every MO·WA tool MUST set a `cache_function` that never caches. CrewAI's cache is off by default, but with `Crew(cache=True)` a repeated read returned the old state after a person had changed the case.
- **CW-8.** The model gets the `summary` as plain text. The full `result` goes only to `on_result` (AC-22). A tool MUST NOT return the result object and leave the text to `format_output_for_agent`: the object then goes into CrewAI's cache.
- **CW-9.** If a name stands twice in the arguments, CrewAI silently keeps the last value. The profile MUST find this in the text of the model's own message, answer `INVALID_ARGUMENT` and send nothing.
- **CW-10.** The model MUST support native tool calling. Otherwise CrewAI reads calls from the model's prose, where the check of CW-9 cannot work. `mowa.run()` refuses such a model before the first call. If the provider refuses tools, CrewAI switches to prose during a run; the hook then stops the run with the same error.
- **CW-11.** One run works on one case. A proposal for another case is refused, and nothing is sent.

## 4. Several calls, errors and time limits

- **CW-12.** CrewAI runs the calls of one message at the same time, in threads. At most one MO·WA write is sent per message; every other write is refused as `STALE`.
- **CW-13. A run that is over MUST NOT write any more.** CrewAI cannot stop its threads: after a time limit or a cancellation, a crew went on in the background, called the model again and recorded a second step. `mowa.run()` therefore closes the run before it returns. After that, its hook stops every model call, its tools refuse every call, and CrewAI's executor is told to stop before its next step, because some model calls skip the hook.
- **CW-14.** `mowa.run()` waits for a write that is already on its way, then puts the host's answer in the history. Other calls that had finished keep their results. Every call still open gets a note that it was interrupted.
- **CW-15.** `Agent.kickoff` does not start again after an error, so `max_retry_limit` has no effect here. A guardrail does repeat the answer, but within the same conversation and with the check of CW-1.
- **CW-16.** Some model calls skip the hook: the forced final answer at `max_iter`, and the steps of `planning`. So `mowa.run()` MUST also check for a pause at the end. `outcome.paused` and `outcome.result` can then both be set. Documentation MUST say that such an answer was written without the check, and must not be used while `paused` is set.

## 5. State and resume

- **CW-17.** The application stores `outcome.reference` (AC-50), which is what the model was last told, and `outcome.history`, a list of plain messages. An older reference and conversation let the model make the same proposal again, although it is told of the first (AC-64).
- **CW-18.** On the first model call, the hook puts the stored history, the new prompt and the news about the case into the message list, in place. The history goes before CrewAI's own request, and the news after it, so that CrewAI's memory still searches for the request. The history MUST NOT be passed to `kickoff`: CrewAI would present its last user message, which can be the news, as "Current Task".
- **CW-33.** CrewAI moves long tool results to temporary files, which are gone after the run. This MUST be off for the run, because the history is kept. Two fields of CrewAI are not saved: `cache_breakpoint`, and `raw_tool_call_parts`, which holds objects that are not JSON.
- **CW-19.** Resuming is calling `mowa.run()` again with both. The prompt can be left out. It is never read as a decision: `{"approved": true}` before a real approval pauses again (AC-30).
- **CW-20.** If the case is still `WAITING`, `mowa.run()` returns the pause without starting the agent, and leaves the history as it was.
- **CW-21.** When `mowa.run()` raises, `Outcome.from_error(error)` returns the reference and the history.
- **CW-22.** When the case has ended, the write tools are not offered. If it ends during the run, they refuse as `STALE`, and nothing is sent.
- **CW-23.** Problems for an operator are those of LC-19. `mowa.run()` raises `MowaOperatorError` before the next model call, or at the end.

## 6. `human_input`

- **CW-24.** `human_input=True` is **not** a MO·WA approval. CrewAI asks in the terminal, **after** the agent's final answer and so after the step was recorded, and passes whatever was typed to the model as feedback. When "approved" was typed, the host's case stayed in `proposed`, while the scripted model could still answer "it is approved".
- **CW-25.** `human_input` belongs to a `Task`, so it does not occur in `mowa.run()`. Documentation MUST warn against using it as an approval.
- **CW-26.** The same holds for `tools_requiring_approval`, which works only in CrewAI's conversational agents: `mowa.run()` refuses an agent that lists a MO·WA tool there.

## 7. Other framework features

| Feature | Rule in v1 |
| --- | --- |
| Crews before or after the MO·WA agent | Allowed, for drafting or for work with the result |
| `mowa.run()` in a `Flow` step | Allowed and recommended. The step returns whether the case paused |
| Delegation and hierarchical crews | Not possible with MO·WA tools (CW-3, CW-4). CrewAI's delegation tool catches **every** exception, the stop included, and tells the manager that its coworker failed |
| CrewAI's checkpoints | Refused for the MO·WA agent, and switched off for the run if a crew that it belongs to has them on. A checkpoint written while a proposal is on its way tells the model on resume: "Call the tool again if you still need it", although the step was recorded |
| `planning=True` | Refused: its steps call the model without the check |
| `memory`, `knowledge_sources` | Allowed. Documentation MUST say that memory can store what the agent answered |
| `response_format`, `guardrail` | Allowed |
| CrewAI's own MCP connection to `mowa-mcp` | Documentation MUST warn against it: it skips the pause, the `expect` check and the lost-answer check |
| Conversational agents | Refused |
| Streaming, synchronous `kickoff`, input files, `from_checkpoint` | Not in v1 |

## 8. Console, telemetry and traces

- **CW-27.** A single agent prints its tool calls to the console **even with `verbose=False`**, payloads included. `mowa.run()` switches this off for its run, unless the application asks for the output with `Mowa(..., console=True)`.
- **CW-28.** CrewAI sends anonymous usage data to `telemetry.crewai.com` by default. According to its source, no prompts or answers are included unless `share_crew` is set. The profile does not change this. Documentation MUST name `CREWAI_DISABLE_TELEMETRY=true`.
- **CW-29.** CrewAI's events contain the payload. If CrewAI's tracing is on, by the environment, by a flow with `tracing=True` or by an active trace session, `mowa.run()` stops with an error before the first model call, unless the application allows it with `Mowa(..., trace_content=True)`. The error MUST name the settings: `CREWAI_TRACING_ENABLED=false`, and `tracing=True` on a flow. On its first run at a terminal, CrewAI also collects a trace and offers to send it. That is switched off for the run.

## 9. Package

- **CW-30.** `mowa-crewai` depends on `crewai` and `mowa-adapter-core` only.
- **CW-31.** It **cannot be installed together with `mowa-openai-agents`**: CrewAI needs `openai` below 3, and the OpenAI Agents SDK needs 3.48 or newer. Documentation MUST say so. In the repository it gets its own environment and lock file, outside the shared workspace.
- **CW-32.** The allowed range is `>=1.15.56,<1.16`, with a weekly test against the newest release. CrewAI released 16 versions between November 12 and December 27, 2026, and this profile relies on details that no version policy covers, such as which exceptions stop a run. The weekly test also tries versions outside the range, so that a break is known early.

## 10. Tests beyond the core suite

| # | Test | Rules |
| --- | --- | --- |
| C1 | Example flow end to end, with history and reference through JSON. From the state of before a proposal: the model is told, and a second proposal is recorded | CW-1, CW-17, CW-18, AC-64 |
| C2 | Resume before approval, three times: no model call, history unchanged | CW-19, CW-20 |
| C3 | Provider error after a write, then a new run: one step, and the model reads the host's answer | CW-14, CW-15, CW-21 |
| C4 | **Time limit and cancellation with a slow neighbour. Wait, then check that nothing more was called or recorded** | CW-13, CW-14 |
| C5 | Two writes in one message; a name given twice; another case; missing arguments | CW-9, CW-11, CW-12 |
| C6 | `max_iter` reached just after a write: reported as paused | CW-16 |
| C7 | One agent, several cases at once: each run pauses on its own case, and the agent keeps no MO·WA tools | CW-3 |
| C8 | A repeated read after a person acted, with a cache handler set on the agent | CW-7 |
| C9 | Search the history, events, console and reference for a marker in the full result, effect ids, facts and the credential | CW-8, CW-27 |
| C10 | Refused before any model call: a crew, `planning`, checkpoints, a model without tool calling, tracing. **Stopped during a run: a switch to calls in prose** | CW-4, CW-10, CW-29 |
| C11 | Case ended before and during a run | CW-22 |
| C12 | Lost write: raises, and a new run sends nothing | CW-23 |
| C13 | In a `Flow` step, between two crews | Section 7 |

## 11. Quickstart must show

A `Flow` with a drafting step and a MO·WA step, the application starting the case, one pause and resume, storing the reference and the history, and the `effect_released` check before an action.
