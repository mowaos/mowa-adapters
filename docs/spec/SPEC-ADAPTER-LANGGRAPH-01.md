# SPEC-ADAPTER-LANGGRAPH-01: LangGraph Profile

- **Version:** 1.1, 2027-01-01. Corrects LG-18
- **Builds on:** [SPEC-ADAPTER-CORE-01](SPEC-ADAPTER-CORE-01.md) 1.2. Its `AC-n` rules apply in full and are not repeated here
- **Package:** `mowa-langgraph` (Python 3.11+)
- **Tested versions:** [versions.md](../versions.md)

---

## 1. Shape

The profile adds two nodes to the application's graph:

```text
START ─► agent ─► mowa_tools ─┬─► mowa_gate ─┬─► agent       turn is READY
           │                  │              ├─► mowa_gate   resumed: look again
           └─► END            │              ├─► END         turn is ENDED
                              │              └─► operator    STUCK, or the case cannot be read
                              └─► operator   a problem that needs an operator
```

| Part | Does | Writes to the host? |
| --- | --- | --- |
| `mowa_tools` | Runs the model's tool calls through the core | Yes |
| `mowa_gate` | Reads the case, derives `turn`, pauses with `interrupt()` | **Never** |
| `route` | Sends the agent's tool calls to `mowa_tools`, or ends the run | No |

`MowaGraph` holds these parts. The two nodes choose their next node themselves, with `Command(goto=…)`.

- **LG-1.** The write and the pause are in separate nodes. LangGraph re-runs an interrupted node from its start on every resume, so a write in the pausing node would be sent again. In a test, the gate ran four times and the write once.
- **LG-2.** `operator` is a node the application supplies. It is reached after a refusal of category `OPERATOR` or `NEEDS_FACTS`, after any `UNKNOWN`, and when the case is `STUCK` or cannot be read. Calls that come later in the same message are not sent.

  If there is no such node, the run raises `MowaOperatorError` with the text the model would have seen, so that a problem is never silent. It raises in a separate node, `mowa_stop`. If `mowa_tools` raised, LangGraph would not save its answer, and running the graph again would send a lost write a second time.
- **LG-3.** There is no `reconcile` node. `STALE` goes back to the agent with the current view (AC-35).

## 2. Client and credentials

- **LG-4.** The client reaches the nodes through a closure or LangGraph's runtime context. It MUST NOT be put in graph state or in `config["configurable"]`.
- **LG-5.** v1 is async only (`ainvoke`, `astream`), because the MCP SDK is async.

## 3. Tools

- **LG-6.** Tools are `StructuredTool`s whose schema has flat parameters named exactly as in AC-8, with no aliases. The schema is the core's own JSON Schema. LangChain does not check it, so the core does, and an extra field is refused as in AC-11. One exception, outside the graph nodes only: LangChain itself drops an argument named `config` or `run_manager` before the tool sees it.
- **LG-7.** The tool message holds the summary. Its `artifact` holds only the reference of AC-50, because LangGraph saves artifacts in checkpoints. The full result goes to an optional `on_result` callback.
- **LG-8.** A thread works on one case: the one in the initial state, or else the first in which the agent records a step. Once a case is bound, `mowa_tools` refuses `mowa_start_case`, and refuses `mowa_propose` for any other case, as `INVALID_ARGUMENT`. Reading other cases stays allowed.
- **LG-9.** The recommended pattern is that the application starts the case through the core, and puts its reference in the initial state. The start tool is left out unless the application asks for it. If a run crashes after `mowa_start_case` but before LangGraph saves the result, the re-run starts a second case.
- **LG-10.** The same tools work in LangChain's agents without the gate. There, a `WAITING` turn is only reported to the model and the application, and documentation MUST say that nothing pauses.

## 4. State

```python
class MowaRef(TypedDict):
    caseId: str
    workflow: str
    state: str
    version: int
    expect: str
    turn: Literal["READY", "WAITING", "ENDED", "STUCK"]


class MowaState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    mowa: MowaRef | None
```

- **LG-11.** Applications may extend `MowaState`. The profile reads and writes only the `mowa` key and the messages of its own tools.

## 5. Pause and resume

- **LG-12.** `mowa_gate` reads the case with `mowa_get_case`, updates `mowa`, and calls `interrupt()` with `mowa.handoff/1` when `turn` is `WAITING`.
- **LG-13.** The application resumes with `Command(resume={"type": "mowa.recheck/1"})`. The gate ignores the value and reads the case again (AC-30). In a test, resuming with `{"approved": true}` before any real approval paused again.
- **LG-14.** Documentation MUST warn against `Command(resume=None)`, which crashes langgraph 1.3.6 with `UnboundLocalError`.
- **LG-15.** The application decides when to resume: by polling the case through the core, or from its own approval screen.
- **LG-16.** After a successful resume, the gate adds one message with the fresh summary, so the model knows what changed. It is built from the case's history, never from the handoff object (AC-28), and holds only the steps that are new, with every effect's status. So the model learns that an effect was rejected. It is a user message that says it is information from the host, never a system message (AC-23). The gate adds it whenever the case differs from what the model last saw.

## 6. Retries, replay and parallel calls

- **LG-17.** `mowa_tools` is never retried or cached, and `mowa_gate` is never cached. The profile sets both explicitly, because `set_node_defaults` would otherwise apply to them: a retry would repeat a write, and a cached gate would answer from the past. The core owns retries.
- **LG-18.** Replaying from an older checkpoint runs the write again. The recorded tool call still carries its original `expect`, so the host answers `STALE` and the call records nothing (AC-45). Nothing is built from `checkpoint_id`. But the model then has the new `expect` and can propose the same again (AC-64), also when the replay starts before the model's message. `STALE` does not tell it which steps were taken, so it may not know of an earlier proposal or its rejection.
- **LG-19.** Several tool calls in one message are allowed. `mowa_tools` runs them in order, so the second proposal with the same `expect` gets `STALE`.

## 7. Tracing

- **LG-20.** LangSmith records tool inputs, including `payloadJson`. The quickstart MUST show how to hide inputs and outputs, and say that messages are stored in checkpoints as well.

## 8. Tests beyond the core suite

| # | Test | Rules |
| --- | --- | --- |
| L1 | Example flow end to end: propose, pause, person approves, resume, effect confirmed, action runs once, report result | LG-1, LG-12, AC-32 |
| L2 | Pause, new process, load from a persistent checkpointer, resume | LG-1, LG-7 |
| L3 | Resume before approval, twice: still paused, one step recorded | LG-13 |
| L4 | Time travel to before the write, and to before the model's message: the old call is `STALE`, a new one with the new `expect` is recorded | LG-18, AC-64 |
| L5 | Two parallel proposals in one model message: one recorded | LG-19 |
| L6 | Search every checkpoint for the credential, facts and effect payloads: none found | LG-4, LG-7 |
| L7 | Crash between write and checkpoint, then re-run: no second step on the case | LG-9, AC-45 |
| L8 | A problem reaches the operator node, or raises. Running the graph again does not repeat the write, even with retries and caching on for the whole graph | LG-2, LG-17 |

## 9. Quickstart must show

`handoffStates` and `handoffEffects` for the example flow, starting the case from the application, one pause and resume, and the `effect_released` check before an action.
