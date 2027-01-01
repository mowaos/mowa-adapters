# mowa-langchain

Let an agent made with LangChain's `create_agent` work on MO·WA cases. The agent proposes, the kernel decides, and the
run pauses while a person must act. Alpha: before 1.0, a minor version may change the API.

If you build your own graph, use [mowa-langgraph](https://pypi.org/project/mowa-langgraph/) instead.

## Install

You need Python 3.11 or later, and Node 22.13 or later for a local host.

```bash
pip install mowa-langchain
npm install -g @mowaos/mcp@0.15.3   # the host, as the command mowa-mcp
```

## Quickstart

It uses the host's bundled example flow, in which a person must approve a tool call before it runs. `model` is any
LangChain chat model that can call tools.

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mowa_adapter_core import Handoff, MowaClient, reference_of
from mowa_langchain import RECHECK, MowaMiddleware

# When must the agent stop and wait? Only you know this about your flow, so always set it.
HANDOFF = Handoff(states=["proposed", "blocked"], effects=["call_tool"])


async def main(model, run_the_tool):
    serve = ["serve", "--example", "--db", "case.db"]
    async with MowaClient.stdio("mowa-mcp", serve, client_name="quickstart") as client:
        agent = create_agent(
            model,
            middleware=[MowaMiddleware(client, HANDOFF)],  # brings the MO·WA tools with it
            checkpointer=InMemorySaver(),  # required; use a persistent one in production
        )

        # The application starts the case, so that a crash cannot start a second one.
        case = (await client.call("mowa_start_case", {})).case
        config = {"configurable": {"thread_id": case.case_id}}
        task = {"messages": [("user", "Search the web for MO·WA.")], "mowa": reference_of(case, HANDOFF)}
        state = await agent.ainvoke(task, config)

        done = set()  # keep this in your database: the action must run once per effect
        while waiting := state.get("__interrupt__"):
            request = waiting[0].value
            print("A person must act:", request["state"], request["waitingFor"], request["effects"])
            input("Press Enter when they have. ")
            for effect in request["effects"]:
                released = await client.effect_released(request["caseId"], effect["effectId"])
                if released and effect["effectId"] not in done:
                    done.add(effect["effectId"])
                    run_the_tool()
            state = await agent.ainvoke(Command(resume=RECHECK), config)
        return state
```

The person acts on the host, in a terminal of their own, in the same folder. Each command asks them to type the case
id:

```bash
mowa-mcp act <caseId> APPROVE_CALL --as HUMAN --db case.db
mowa-mcp confirm <effectId> --db case.db
```

## Good to know

- **A checkpointer is required.** Without one, the proposal is recorded and the run stops at the pause, but you cannot
  resume it.
- **Resuming approves nothing.** The value is ignored and the case is read again. Don't use `Command(resume=None)`: it
  crashes langgraph 1.3.6.
- **Always resume from the latest checkpoint.** If you go back to before a proposal, the host refuses the old call as
  `STALE`, but the model isn't told that it already proposed this. It can then make the same proposal again, even if a
  person rejected the first. The host accepts that as a new proposal, which needs its own decision. The same can
  happen after a crash that lost the latest state.
- **Never go back to before a proposal whose action has already run.** If a person approves the second proposal, the
  action runs again. Its `effectId` is new, so a check that an action runs once per effect doesn't stop it. If you
  can't rule this out, also check for something that identifies the action itself, such as the number of the invoice
  to pay.
- **`HumanInTheLoopMiddleware` is not a MO·WA approval.** You can use it to check or edit a proposal before it is sent.
  After "approve", the case still waits for a person at the host.
- **One proposal per message.** LangChain runs the tool calls of one message at the same time, so only the first
  proposal is sent. The model is told to read the case and decide again.
- **Your own tools run beside a proposal,** possibly before it. Put an action that needs approval behind
  `effect_released`, as above, and never give the agent an ungoverned tool that does the same thing.
- **Problems that need an operator** (a lost write, broken facts, an unknown refusal, a case that is stuck) raise
  `MowaOperatorError`. Running the agent again without new input raises it again and sends nothing. New input clears
  it.
- **`on_result`** gets every full result. If it raises, the run stops with `MowaOperatorError` once the host's answer
  is saved.
- **When the case has ended,** the model still gives a final answer, without the tools that write.
- **One conversation, one case.** Pass `"mowa": None` or another reference as input to change it.
- **Middleware that must leave the MO·WA tools alone:** `LLMToolEmulator`, which invents their answers, and anything
  that caches tool results. Give `ToolRetryMiddleware` only your own tools.
- **Payloads are visible in two places.** Checkpoints keep the whole conversation, including `payloadJson`. LangSmith
  records it too, unless you set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`.
- **Before production,** read the [threat notes](https://github.com/mowaos/mowa-adapters/blob/main/docs/threats.md).
- **Async only.** Use `ainvoke` or `astream`.
