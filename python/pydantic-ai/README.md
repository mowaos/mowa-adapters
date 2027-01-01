# mowa-pydantic-ai

Let an agent made with [Pydantic AI](https://ai.pydantic.dev/) work on MO·WA cases. The agent proposes, the kernel
decides, and the run pauses while a person must act. Alpha: before 1.0, a minor version may change the API.

## Install

You need Python 3.11 or later, and Node 22.13 or later for a local host.

```bash
pip install mowa-pydantic-ai
npm install -g @mowaos/mcp@0.15.3   # the host, as the command mowa-mcp
```

This installs `pydantic-ai-slim`, which brings no model provider. Add the one you use, for example
`pip install "pydantic-ai-slim[google]"`.

## Quickstart

It uses the host's bundled example flow, in which a person must approve a tool call before it runs. `model` is any model
Pydantic AI accepts that can call tools.

```python
from mowa_adapter_core import Handoff, MowaClient, reference_of
from mowa_pydantic_ai import Mowa
from pydantic_ai import Agent

# When must the agent stop and wait? Only you know this about your flow, so always set it.
HANDOFF = Handoff(states=["proposed", "blocked"], effects=["call_tool"])


async def main(model, run_the_tool):
    serve = ["serve", "--example", "--db", "case.db"]
    async with MowaClient.stdio("mowa-mcp", serve, client_name="quickstart") as client:
        mowa = Mowa(client, HANDOFF)
        agent = Agent(model)  # mowa.run adds the MO·WA tools

        # The application starts the case, so that a crash cannot start a second one.
        case = (await client.call("mowa_start_case", {})).case
        task = f"Search the web for MO·WA. Your case is {case.case_id}."
        # mowa.run takes the place of agent.run
        outcome = await mowa.run(agent, task, reference_of(case, HANDOFF))

        done = set()  # keep this in your database: the action must run once per effect
        while request := outcome.paused:
            # Store outcome.reference and outcome.history here if the person may take a while.
            print("A person must act:", request["state"], request["waitingFor"], request["effects"])
            input("Press Enter when they have. ")
            for effect in request["effects"]:
                released = await client.effect_released(request["caseId"], effect["effectId"])
                if released and effect["effectId"] not in done:
                    done.add(effect["effectId"])
                    run_the_tool()
            # Resume: no new prompt, but the reference and the history from last time.
            outcome = await mowa.run(agent, None, outcome.reference, message_history=outcome.history)
        return outcome.result.output
```

The person acts on the host, in a terminal of their own, in the same folder. Each command asks them to type the case
id:

```bash
mowa-mcp act <caseId> APPROVE_CALL --as HUMAN --db case.db
mowa-mcp confirm <effectId> --db case.db
```

## Good to know

- **Always start the agent with `mowa.run`.** It takes the options of `agent.run`, and the MO·WA tools exist only there.
  An agent that you call from a tool doesn't get them.
- **Resuming approves nothing.** Whatever prompt you pass, the case is read again first. While a person still has to act,
  the model is not called and your prompt is not saved, so pass it again later.
- **Store `outcome.reference` and `outcome.history` together.** The reference says what the model was last told. The next
  run uses it to tell the model what has happened since. Store the history as JSON with Pydantic AI's
  `ModelMessagesTypeAdapter`.
- **Always resume from the latest reference and history.** If you go back to before a proposal, the model is told what
  has happened since, but it can still make the same proposal again, even if a person rejected the first. The host
  accepts that as a new proposal, which needs its own decision. The same can happen after a crash that lost the latest
  state.
- **Never go back to before a proposal whose action has already run.** If a person approves the second proposal, the
  action runs again. Its `effectId` is new, so a check that an action runs once per effect doesn't stop it. If you
  can't rule this out, also check for something that identifies the action itself, such as the number of the invoice
  to pay.
- **Check `outcome.paused` before you use `outcome.result`.** A model can give its final answer in the same message as a
  proposal. Both are then set, and that answer was written before the host had replied.
- **Don't use `end_strategy="early"`.** The framework then drops a proposal that comes with a final answer, and the answer
  may still claim that it was made.
- **The model gets a short summary.** The full result goes only to `on_result`:
  `Mowa(client, HANDOFF, on_result=lambda tool, result: ...)`. Don't put it into the conversation yourself, for example
  as a `ToolReturn`'s `metadata`: Pydantic AI saves that with the messages. If `on_result` raises, the run stops with
  `MowaOperatorError`.
- **Tracing:** if your traces include content, as they do by default with Logfire, `mowa.run` raises a `UserError` before
  it calls the model, because payloads would be traced. Set `include_content=False` where you turn tracing on:
  `logfire.instrument_pydantic_ai(include_content=False)` or `InstrumentationSettings(include_content=False)`. To allow it
  instead, use `Mowa(..., trace_content=True)`. Names and times are still traced, and a pause shows as an error.
- **Pydantic AI's `requires_approval` is not a MO·WA approval.** With `mowa.run(..., needs_approval=True)` you can check a
  proposal before it is sent; your agent's `output_type` must then include `DeferredToolRequests`. Afterwards the case
  still waits for a person at the host. While `outcome.paused` is set, keep any `deferred_tool_results`, and pass them
  again when you resume.
- **Never raise `ApprovalRequired` in a tool of your own that writes to MO·WA.** Approving runs the tool again.
- **One proposal per message.** The framework runs the tool calls of one message at the same time, so only the first
  proposal is sent. The model is told to read the case and decide again.
- **Your own tools run beside a proposal,** possibly before it. Put an action that needs approval behind
  `effect_released`, as above, and never give the agent an ungoverned tool that does the same thing.
- **If a run fails, is cancelled or times out,** `Outcome.from_error(error)` gives the reference and history to go on with.
  They include the host's answer to a proposal that was under way.
- **Problems that need an operator** (a lost write, broken facts, an unknown refusal, a case that is stuck) raise
  `MowaOperatorError`. Its `outcome` has the reference and history to go on with. Running again counts as the operator's
  decision to continue, and never repeats a write.
- **When the case has ended,** the model still gives a final answer, without the tools that write.
- **The history holds the whole conversation,** including `payloadJson`. Never put the client in `deps`.
- **Don't connect Pydantic AI's own MCP client to the MO·WA host.** It would skip the pause and the checks.
- **Not supported yet:** `run_stream`, `run_stream_events`, `iter`, `run_sync`, `conversation=`, `compact=`, realtime
  sessions, and durable execution (Temporal, DBOS, Prefect).
- **Before production,** read the [threat notes](https://github.com/mowaos/mowa-adapters/blob/main/docs/threats.md).
