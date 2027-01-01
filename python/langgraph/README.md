# mowa-langgraph

Let a LangGraph agent work on MO·WA cases. The agent proposes, the kernel decides, and the run pauses while a person
must act. Alpha: before 1.0, a minor version may change the API.

## Install

You need Python 3.11 or later, and Node 22.13 or later for a local host.

```bash
pip install mowa-langgraph
npm install -g @mowaos/mcp@0.15.3   # the host, as the command mowa-mcp
```

## Quickstart

It uses the host's bundled example flow, in which a person must approve a tool call before it runs. `model` is any
LangChain chat model that can call tools.

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from mowa_adapter_core import Handoff, MowaClient, reference_of
from mowa_langgraph import RECHECK, MowaGraph, MowaState

# When must the agent stop and wait? Only you know this about your flow, so always set it.
HANDOFF = Handoff(states=["proposed", "blocked"], effects=["call_tool"])


async def main(model, run_the_tool):
    serve = ["serve", "--example", "--db", "case.db"]
    async with MowaClient.stdio("mowa-mcp", serve, client_name="quickstart") as client:
        mowa = MowaGraph(client, HANDOFF)
        bound_model = model.bind_tools(mowa.tools)

        async def agent(state):
            return {"messages": [await bound_model.ainvoke(state["messages"])]}

        builder = StateGraph(MowaState)
        builder.add_node("agent", agent)
        mowa.add_to(builder)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", mowa.route)
        graph = builder.compile(checkpointer=InMemorySaver())  # use a persistent one in production

        # The application starts the case, so that a crash cannot start a second one.
        case = (await client.call("mowa_start_case", {})).case
        config = {"configurable": {"thread_id": case.case_id}}
        task = {"messages": [("user", "Search the web for MO·WA.")], "mowa": reference_of(case, HANDOFF)}
        state = await graph.ainvoke(task, config)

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
            state = await graph.ainvoke(Command(resume=RECHECK), config)
        return state
```

The person acts on the host, in a terminal of their own, in the same folder. Each command asks them to type the case
id:

```bash
mowa-mcp act <caseId> APPROVE_CALL --as HUMAN --db case.db
mowa-mcp confirm <effectId> --db case.db
```

## Good to know

- **Resuming approves nothing.** The gate ignores the value and reads the case again. Don't use `Command(resume=None)`:
  it crashes langgraph 1.3.6.
- **Always resume from the latest checkpoint.** If you go back to before a proposal, the host refuses the old call as
  `STALE`, but the model isn't told that it already proposed this. It can then make the same proposal again, even if a
  person rejected the first. The host accepts that as a new proposal, which needs its own decision. The same can
  happen after a crash that lost the latest state.
- **Never go back to before a proposal whose action has already run.** If a person approves the second proposal, the
  action runs again. Its `effectId` is new, so a check that an action runs once per effect doesn't stop it. If you
  can't rule this out, also check for something that identifies the action itself, such as the number of the invoice
  to pay.
- **Problems that need an operator** (a lost write, broken facts, an unknown refusal) go to your node if you pass
  `operator="its_name"`. Otherwise the run raises `MowaOperatorError`. To get full results, pass `on_result`.
- **`on_result` runs after a write is recorded.** If it raises, LangGraph has not saved the answer. Running the graph
  again then sends the proposal again with its old `expect`, and the host refuses that call as `STALE`.
- **One conversation, one case.** Set `mowa` to `None` in the state to begin with another.
- **Other tools** go in `MowaGraph(..., other_tools=[...])`. Never give the agent an ungoverned tool for an action that
  the case governs. Tools that return a LangGraph `Command` are not supported there.
- **Without the graph nodes,** `mowa_tools(client, HANDOFF)` gives plain LangChain tools. Then nothing pauses: that a
  person must act is only reported to the model.
- **Payloads are visible in two places.** Checkpoints keep the whole conversation, including `payloadJson`. LangSmith
  records it too, unless you set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`.
- **Before production,** read the [threat notes](https://github.com/mowaos/mowa-adapters/blob/main/docs/threats.md).
- **Async only.** Use `ainvoke` or `astream`.
