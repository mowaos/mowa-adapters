# Threat notes

What the adapters protect against, what they leave to the host, and what remains for your application to do.
They describe `mowa-adapter-core` 0.1 and 0.2, `mowa-langgraph` 0.1 and 0.2, `mowa-langchain` 0.1,
`mowa-openai-agents` 0.1, `mowa-pydantic-ai` 0.1, `mowa-crewai` 0.1 and `mowa-agent-framework` 0.1.

## Who is trusted

| Part | Trust |
| --- | --- |
| The host and its kernel | Trusted. They decide, record, and say who acted. **No security property depends on the adapter** |
| Your application | Trusted. It holds the credential, starts cases and carries out approved actions |
| The model, and everything it reads | Not trusted. It may be wrong, or follow instructions planted in a web page or document |
| Text from the host, such as messages and state names | Data. It reaches the model in tool results or user messages, never as a system message |

A person approves on the host. That path never goes through the adapter.

## What the adapters do about it

| Threat | Protection |
| --- | --- |
| The model claims to be a person, or supplies its own facts | The tools have no such fields, and an extra argument is refused before anything is sent. The host sets the actor itself |
| A payload that a person and a program would read differently: duplicate keys, inexact numbers, broken Unicode | Refused before it is sent |
| Two proposals made from the same view of a case | One write at a time per case in a process. The second gets `STALE` |
| The answer to a write is lost, and the write is repeated | It is never sent again. The result is `UNKNOWN`, unless the history proves that it was recorded |
| A run is resumed with a forged or premature "approved" | The value is ignored. The case is read again |
| A framework's own "approve" is taken for an approval on the host | In LangChain, the OpenAI Agents SDK, Pydantic AI and Agent Framework it only lets the proposal be sent. The case still waits for a person at the host. CrewAI's `human_input` asks only after the step was recorded |
| An action runs without approval | `effect_released` is true only when that exact effect was confirmed on the host. If the host cannot be asked, it is false |
| A checkpoint is replayed, or a run crashes halfway | The original `expect` is sent, so the host refuses the repeated call. The model can still propose the same again: see number 4 below |
| A framework goes on after a time limit or a cancellation, and writes again | CrewAI does this. `mowa.run` closes the run first: its tools then refuse every call, and its check stops the next model call |
| Facts, effect payloads or details of the host reach the model | The model gets a short summary built from named fields. Host text about failures is replaced |
| Traces carry payloads to a third party | `mowa.run` turns off the OpenAI Agents SDK's trace content by default, and refuses to start a Pydantic AI or Agent Framework run whose content is traced, or a CrewAI run while CrewAI's tracing is on. For LangSmith, see below |
| The credential leaks through errors, logs or saved state | It is kept out of all of them. A URL that contains a password is refused |
| The host's history goes backwards, for example after a restored backup | `HOST_INCONSISTENT`: no more writes to that case from this client |

## What is left to you

1. **Don't give the agent another way to do the governed action.** The approval is worth nothing if the model also has a
   shell, or an ungoverned tool, that does the same thing.
2. **Keep the agent away from the host's files and commands.** On a local host, a person approves with a command. An
   agent with a shell under the same account could run it. See the host's own README on using a separate account.
3. **Make the action idempotent,** keyed on `effectId`. A resumed run can reach it twice.
4. **Resume from the latest saved state.** From an older one, or after a crash that lost the latest, the model can make the
   same proposal again, even if a person rejected it or its action has already run. The host records that as a new
   proposal, which needs its own decision. Its `effectId` is new, so number 3 doesn't stop a second action. Where that
   would do harm, also check for something that identifies the action itself, such as the number of the invoice to pay.
5. **Set the handover states and effects.** Without them, a run pauses only when the agent has no move left.
6. **Treat payloads as public to everyone who can read the record.** They are kept permanently. They are also in your
   checkpoints, sessions, message histories and saved run states, and in LangSmith unless you hide inputs and outputs.
7. **Use TLS for a remote host.** The adapter does not refuse `http://`, and a token sent over it can be read.
8. **Give each agent its own credential.** Never give an adapter a person's.
9. **Keep the `mcp` logger above `DEBUG`.** At that level the MCP SDK logs whole messages, payloads included.
10. **Decide who looks at `UNKNOWN`.** On hosts that don't return the write's trace, every lost write ends there.

## Known limits

- With a local `@mowaos/mcp` 0.15.0 host, two **processes** that write to one case at the same moment can both be
  recorded for the same `expect`. This is fixed in 0.15.1. If you must stay on 0.15.0, use one process per case.
- On a local host, the agent's name is a label that your application chooses, not proof of identity.
- If a run crashes just after the **agent** started a case, running it again can start a second one. Let the application
  start cases, as the quickstart does.
- The adapters don't limit how often a model proposes. Set a recursion limit in LangGraph or LangChain, or
  `max_turns` in the OpenAI Agents SDK, `usage_limits` in Pydantic AI, `max_iter` in CrewAI, or `max_iterations` in Agent
  Framework's `function_invocation_configuration`.
