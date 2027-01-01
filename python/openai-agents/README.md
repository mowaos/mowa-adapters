# mowa-openai-agents

Let an agent made with the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) work on MO·WA cases. The
agent proposes, the kernel decides, and the run pauses while a person must act. Alpha: before 1.0, a minor version may
change the API.

## Install

You need Python 3.11 or later, and Node 22.13 or later for a local host.

```bash
pip install mowa-openai-agents
npm install -g @mowaos/mcp@0.15.3   # the host, as the command mowa-mcp
```

## Quickstart

It uses the host's bundled example flow, in which a person must approve a tool call before it runs. `model` is any model
the SDK accepts that can call tools.

```python
from agents import Agent, SQLiteSession
from mowa_adapter_core import Handoff, MowaClient, reference_of
from mowa_openai_agents import Mowa

# When must the agent stop and wait? Only you know this about your flow, so always set it.
HANDOFF = Handoff(states=["proposed", "blocked"], effects=["call_tool"])


async def main(model, run_the_tool):
    serve = ["serve", "--example", "--db", "case.db"]
    async with MowaClient.stdio("mowa-mcp", serve, client_name="quickstart") as client:
        mowa = Mowa(client, HANDOFF)
        agent = Agent(name="assistant", model=model, tools=mowa.tools())

        # The application starts the case, so that a crash cannot start a second one.
        case = (await client.call("mowa_start_case", {})).case
        session = SQLiteSession(case.case_id, "sessions.db")
        task = f"Search the web for MO·WA. Your case is {case.case_id}."
        # mowa.run takes the place of Runner.run
        outcome = await mowa.run(agent, task, reference_of(case, HANDOFF), session=session)

        done = set()  # keep this in your database: the action must run once per effect
        while request := outcome.paused:
            print("A person must act:", request["state"], request["waitingFor"], request["effects"])
            input("Press Enter when they have. ")
            for effect in request["effects"]:
                released = await client.effect_released(request["caseId"], effect["effectId"])
                if released and effect["effectId"] not in done:
                    done.add(effect["effectId"])
                    run_the_tool()
            # Resume: no new input, and the reference from last time. Store that next to the session.
            outcome = await mowa.run(agent, [], outcome.reference, session=session)
        return outcome.result.final_output
```

The person acts on the host, in a terminal of their own, in the same folder. Each command asks them to type the case
id:

```bash
mowa-mcp act <caseId> APPROVE_CALL --as HUMAN --db case.db
mowa-mcp confirm <effectId> --db case.db
```

## Good to know

- **Always start the agent with `mowa.run`.** In `Runner.run`, the MO·WA tools raise an error and send nothing, because
  nothing would pause there.
- **Resuming approves nothing.** Whatever input you pass, the case is read again first. While a person still has to act,
  the model is not called and your input is not saved, so pass it again later.
- **Store `outcome.reference`.** It says what the model was last told. The next run uses it to tell the model what has
  happened since.
- **Always resume from the latest reference and conversation.** If you go back to before a proposal, the model is told
  what has happened since, but it can still make the same proposal again, even if a person rejected the first. The
  host accepts that as a new proposal, which needs its own decision. The same can happen after a crash that lost the
  latest state.
- **Never go back to before a proposal whose action has already run.** If a person approves the second proposal, the
  action runs again. Its `effectId` is new, so a check that an action runs once per effect doesn't stop it. If you
  can't rule this out, also check for something that identifies the action itself, such as the number of the invoice
  to pay.
- **Without a session,** pass `outcome.history` as the input of the next run.
- **Handoffs between agents work.** An agent used as a tool (`as_tool`) cannot use the MO·WA tools: it would go on while
  a person must act.
- **The SDK's `needs_approval` is not a MO·WA approval.** With `mowa.tools(needs_approval=True)` you can check a proposal
  before it is sent. Afterwards the case still waits for a person at the host. If `outcome.result.interruptions` is not
  empty, answer those first, and pass the SDK's `RunState` to `mowa.run`.
- **One proposal per message.** The SDK runs the tool calls of one message at the same time, so only the first proposal
  is sent. The model is told to read the case and decide again.
- **Your own tools run beside a proposal,** possibly before it. Put an action that needs approval behind
  `effect_released`, as above, and never give the agent an ungoverned tool that does the same thing.
- **If one of your tools ends the run with an error,** a proposal in the same message may be recorded but missing from
  the conversation. Run again with the reference you had, and the model is told about it.
- **Problems that need an operator** (a lost write, broken facts, an unknown refusal, a case that is stuck) raise
  `MowaOperatorError`. Its `outcome` has the reference and history to go on with. Running again counts as the operator's
  decision to continue, and never repeats a write.
- **`on_result`** gets every full result. If it raises, the run stops with `MowaOperatorError`.
- **When the case has ended,** the model still gives a final answer, without the tools that write.
- **Tracing:** the SDK sends traces to OpenAI when an OpenAI key is set, and by default they hold tool inputs, such as
  `payloadJson`. `mowa.run` turns that off for the whole run; `Mowa(..., trace_sensitive_data=True)` turns it on again.
  Names and times are still traced, and a pause shows as an error. To trace nothing, use
  `RunConfig(tracing_disabled=True)`.
- **Sessions and saved run states hold the whole conversation,** including `payloadJson`. Never put the client in the
  SDK's `context`.
- **Don't connect the SDK's own MCP client to the MO·WA host.** It would skip the pause and the checks.
- **Not supported yet:** streaming, `run_sync`, conversations kept by OpenAI's server (`conversation_id`,
  `previous_response_id`), and realtime, voice and sandbox agents.
- **Before production,** read the [threat notes](https://github.com/mowaos/mowa-adapters/blob/main/docs/threats.md).
