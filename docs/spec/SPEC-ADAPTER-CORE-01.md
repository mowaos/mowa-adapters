# SPEC-ADAPTER-CORE-01: Shared Adapter Contract

- **Version:** 1.2, 2027-01-01. Limits AC-45 to the repeated call and adds AC-64 (going back to before a write). 1.1 changed AC-14 and added AC-63
- **Applies to:** every MO·WA agent-framework adapter
- **Host baseline:** `@mowaos/mcp` 0.15.3. What this document says about it also holds for 0.15.0 to 0.15.2, except the `expect` race in 0.15.0 (section 8.4)

This document says how an adapter talks to a MO·WA host, and what it owes the agent, the application and the person who approves. Where it disagrees with the host's released behaviour, the host wins and this document must be corrected.

MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119. Rules are numbered `AC-n` so that tests and framework specs can cite them.

---

## 1. Scope

### 1.1 Purpose

An adapter lets an agent built in a framework work on MO·WA cases. The agent proposes moves, the kernel decides, and people approve. The adapter adds what a generic MCP client lacks:

- credentials bound by the application;
- strict payload checks;
- a clear result for every call, including "we don't know";
- pausing and resuming when a person is needed;
- safe traces.

### 1.2 Decisions this version rests on

| Decision | Consequence |
| --- | --- |
| The adapters follow the host | Host tool names, fields and codes are used as they are |
| MCP is the only way to the host in v1 | An adapter uses the host's MCP tools and no other interface |
| Python first | TypeScript follows, against the same fixtures (section 11) |

### 1.3 Not in scope

- Kernel execution, signing, or holding a person's key.
- Approving moves, confirming or rejecting effects, setting facts, migrating cases.
- Choosing or listing flows. The host is configured with the flow for new cases.
- Anchoring. It happens between the host and the issuer, and no MCP response reports it.
- Exporting bundles as an agent tool (section 9).

### 1.4 Terms

| Term | Meaning |
| --- | --- |
| **Host** | The MCP server that runs the kernel, such as `mowa-mcp serve`. It can be local, over stdio, or remote, over HTTP |
| **Application** | The developer's program that embeds the framework and the adapter |
| **Core** | The per-language package that implements this document |
| **Profile** | A thin framework package on top of the core |
| **Case** | One workflow instance, identified by `caseId` |
| **View** | The host's `CaseView` object: a case as the agent sees it |

---

## 2. Architecture

```text
 model ── framework ── profile ── core ── MCP ── host ── kernel
                                                  ▲
                              person ─────────────┘  (never through the adapter)
```

- **AC-1.** Each language has one core. It owns the MCP client, schemas, payload checks, result types, retry rules and redaction. Profiles MUST NOT reimplement these.
- **AC-2.** A profile only maps core results onto its framework: tool registration, pause and resume, state, and tracing hooks.
- **AC-3.** No security property may depend on the adapter. The host enforces the rules; adapter checks give earlier and clearer errors.

---

## 3. Identity and credentials

- **AC-4.** The application supplies the connection and its credential when it builds the client. Neither may appear in a tool schema, tool result, prompt, checkpoint, log or trace.
- **AC-5.** The adapter MUST NOT send an actor. The host sets it, and it is always of type `AI`:
  - on a remote host, from the credential;
  - on a local stdio host, as `ai:<client name>`, from the `clientInfo.name` the application configures. This is a label, not proof of identity.
- **AC-6.** Each agent identity that must be distinguishable in the record needs its own credential, and so its own client. A client MUST NOT be shared between callers that need different credentials.
- **AC-7.** An adapter MUST NOT accept a person's credential or signing key.

---

## 4. Tools

### 4.1 The five tools

- **AC-8.** The core exposes exactly these tools, under the host's own names:

| Tool | Input shown to the model | Writes? |
| --- | --- | --- |
| `mowa_list_cases` | `limit?` (integer, 1 to 200; the host's default is 20) | No |
| `mowa_start_case` | `payloadJson?` | Yes |
| `mowa_list_actions` | `caseId` | No |
| `mowa_propose` | `caseId`, `event`, `expect`, `payloadJson?` | Yes |
| `mowa_get_case` | `caseId` | No |

- **AC-9.** At connection, the core MUST read `tools/list` and check that all five tools exist with the input fields used here. If not, it fails with `INCOMPATIBLE_HOST` before any call is made. A field the host requires and the core does not send is also `INCOMPATIBLE_HOST`. Extra host tools are ignored, never exposed.

  Opening a connection is the one place where the core raises an exception; it carries the refusal. When it reconnects later, the refusal is the call's result.
- **AC-10.** Applications MAY expose fewer tools, for example only the three read-only ones.

### 4.2 Two deliberate differences from the host's schema

1. **`expect` is required on `mowa_propose`.** It is optional on the host. Without it, an agent can act on a case that changed since it last looked.
2. **The model gives `payloadJson`, a string of JSON text, instead of `payload`, an object.** Frameworks parse tool arguments before an adapter sees them, so duplicate keys in an object are already lost. Some strict schema modes also refuse free-form objects. The core parses the string (section 5) and sends the host an ordinary `payload` object.

### 4.3 Field rules

| Field | Rule |
| --- | --- |
| `caseId`, `event` | 1 to 64 characters of `A-Z a-z 0-9 _ . : -` |
| `expect` | 64 lowercase hex characters, copied from the latest view |
| `payloadJson` | Section 5. Leaving it out means `{}` |

- **AC-11.** Input schemas are strict: an unknown field is refused as `INVALID_ARGUMENT` and nothing is sent. The 0.15 host silently ignores unknown arguments, so a model that sends `actor` or `facts` would otherwise believe they counted.
- **AC-12.** `caseId` for a new case, the event `CASE_STARTED`, the time and the facts all come from the host. No tool accepts them.
- **AC-13.** Fields MUST be top-level tool parameters with the names above, in every framework. A wrapper such as `args` or `input` is not allowed.
- **AC-14.** Tool descriptions come from the core, so every framework shows the model the same text. They MUST say:
  - which refusals the model may answer with another call (`FIX_CALL` and `REREAD`, section 8.1), and that any other refusal is a decision, not an error to work around;
  - that proposing an action is not doing it, and that the model must not carry it out before it is approved and released;
  - that `payloadJson` has no format of its own, and how to write decimals and several values.

---

## 5. Payload checks

- **AC-15.** The core parses `payloadJson` with a strict parser. It refuses the following as `INVALID_PAYLOAD`, naming the first problem and its position, and sends nothing:
  - text that is not valid JSON, or whose top level is not an object;
  - the same key twice in one object, at any depth, compared after unescaping;
  - any number written with a fraction or exponent (`1.5`, `1.0`, `1e3`), and `-0`;
  - an integer outside ±(2^53 − 1);
  - objects or arrays nested more than 64 levels deep;
  - `NaN` or `Infinity`;
  - a string or key with an unpaired surrogate.

  A standard parser with a duplicate-key hook is not enough: numbers must be judged by their text, before conversion, and surrogates after unescaping. The core never repairs a payload.
- **AC-16.** The core does not check payload size or business fields. The host's limit (16 KiB in 0.15) and rules may change, so the host's answer is final.
- **AC-17.** The core MUST NOT scan payloads for words such as `actor` or `facts`. The payload is untrusted data and gives no authority, so those keys are harmless there, and a text search is easy to evade and refuses legitimate data.
- **AC-18.** Payloads are recorded and hashed permanently. Adapter documentation MUST tell developers not to put secrets or unnecessary personal data in them.

---

## 6. Results

### 6.1 One result type

- **AC-19.** Every core call returns exactly one of these. Expected outcomes are values, not exceptions.

| `outcome` | Meaning | Fields |
| --- | --- | --- |
| `OK` | A read succeeded | `data` |
| `COMMITTED` | The step is recorded | `case` (view), `step` |
| `REFUSED` | Nothing was recorded by this call | `code`, `category`, `message`, `current?` (view), `source` (`HOST` or `ADAPTER`) |
| `UNKNOWN` | A write was sent, and whether it was recorded is not known | `code` (`RESULT_LOST`, `INCOMPATIBLE_HOST` or the host's own), `message`, `current?` (view) |

- **AC-20.** `COMMITTED` with `step.guardFailed: true` is a recorded step that the flow sent to its fallback state. It is neither an error nor a success of the intended move, and the summary for the model MUST say so.

- **AC-62.** On a write, an answer that says the host *failed*, rather than decided, does not prove that nothing was recorded, whatever its message says. The core returns `UNKNOWN` for the codes `HOST_ERROR` and `INTERNAL`, and for any JSON-RPC error other than an expired session. It then checks the history as in AC-38. A host can fail after its commit, while it prepares the answer. Since 0.15.3 the local host then says that the step was recorded, still with the code `HOST_ERROR`. On a read, these codes stay `REFUSED` with category `OPERATOR`.

### 6.2 Host shapes

Types from `@mowaos/mcp` 0.15.3, returned in `structuredContent`:

```ts
interface CaseView {
  caseId: string;
  workflow: string;              // "<flow id>@<version>"
  state: string;
  terminal: boolean;
  version: number;
  expect: string;                // the case's latest resultHash
  actions: { event: string; to: string; guarded: boolean; onGuardFail?: string }[];
  waitingFor: { event: string; to: string; allowedActors: string[] }[];
  awaitingConfirmation: { effectId: string; kind: string; payload: unknown }[];
  facts: Record<string, string | number>;
}
interface Step {
  version: number; event: string; from: string | null; to: string;
  guardFailed: boolean; decisionHash: string; resultHash: string;
  effects: { effectId: string; kind: string; status: string }[];
}
// mowa_start_case, mowa_propose: { ok: true, case: CaseView, step: Step }
//                             or { ok: false, code, message, details?, current?: CaseView }
// mowa_list_actions:             CaseView
// mowa_list_cases:               { cases: { caseId, workflow, state, version }[] }
// mowa_get_case:                 { case: CaseView, steps: StepSummary[], effects: EffectSummary[] }
// StepSummary:   { version, event, actor, from, to, guardFailed, at, resultHash, traceparent? }
// EffectSummary: { effectId, kind, payload, status }
```

- **AC-21.** Response models MUST ignore unknown fields, so that a host may add some. A missing or wrongly typed required field is `INCOMPATIBLE_HOST` on a read, and `UNKNOWN` on a write.

- **AC-60.** `result` MUST NOT be placed anywhere a framework persists. Some frameworks save a tool's "artifact" with the conversation. There, the artifact holds only the reference of AC-50, and the full result goes to the application through a callback.

### 6.3 What the model sees, and what the application sees

- **AC-22.** The core returns two things: a short `summary` for the model, and the full `result` for the application. A profile MUST keep `result` out of the model's context.

| Item | Model | Application |
| --- | --- | --- |
| `caseId`, `state`, `expect`, outcome, code | Yes | Yes |
| `terminal` | As `turn: ENDED` | Yes |
| The host's message | Only as AC-61 allows | Yes |
| `actions`, `waitingFor`, and kinds of effects waiting | Yes | Yes |
| `turn` (section 7) | Yes | Yes |
| `facts` | No | Yes |
| Effect payloads and `effectId` | No | Yes |
| Hashes other than `expect` | No | Yes |
| The host's bundle `resource_link` | No (dropped) | No (dropped) |

`mowa_get_case` also gives the model each step's version, event, actor, from, to and `guardFailed`, and each effect's kind and status.

- **AC-61.** The model sees the host's own `message` only for the categories `FIX_CALL`, `REREAD`, `NEEDS_PERSON` and `ENDED` (section 8.1). For `NEEDS_FACTS` and `OPERATOR`, and for every `UNKNOWN`, it sees fixed wording from the core, and the application gets the host's text. Those messages can describe the host itself: `HOST_FACTS_INVALID` can contain the full path of the host's facts file.

- **AC-63.** The adapter's own `INVALID_PAYLOAD` and `INVALID_ARGUMENT` messages MUST tell the model to correct the call and send it again. The fixed wording for `UNKNOWN` MUST tell it not to send the write again, and to tell the user that the outcome was unknown, even if the history shows a matching step later: another run with the same credential could have made that step (AC-38).

- **AC-23.** Text from the host is data. A profile MUST NOT place it in a system prompt.

---

## 7. Whose turn it is

Approval in MO·WA has two forms: a **move** that only a person may make (`waitingFor`), and an **effect** that waits for a person's confirmation (`awaitingConfirmation`). An adapter must handle both.

Neither list alone means the agent must stop. In the bundled example flow, `CLOSE` waits for a person in the very first state, while the agent is free to act. And in `proposed`, where a person must approve, the agent can still `WITHDRAW`. Only the developer knows which states are handovers.

- **AC-24.** The application MAY configure `handoffStates` (state names) and `handoffEffects` (effect kinds). For the example flow: `["proposed", "blocked"]` and `["call_tool"]`.
- **AC-25.** The core derives `turn` from a view. The first matching row wins:

| `turn` | When |
| --- | --- |
| `ENDED` | `terminal` is true |
| `WAITING` | `state` is in `handoffStates`, or a waiting effect's kind is in `handoffEffects` |
| `READY` | `actions` is not empty |
| `WAITING` | `waitingFor` or `awaitingConfirmation` is not empty |
| `STUCK` | Otherwise. Nobody can move the case; an operator must look |

- **AC-26.** A run finishes because `turn` is `ENDED`, never because `actions` is empty.
- **AC-27.** `turn` guides the agent loop. It is not a security control.

### 7.1 Pausing

- **AC-28.** When `turn` is `WAITING`, a profile pauses with its framework's own mechanism and hands over this object, which holds no payloads, facts or message text:

```json
{
  "type": "mowa.handoff/1",
  "caseId": "case-1a2b3c4d5e6f",
  "workflow": "example.agent-tool-guardrail@1",
  "state": "proposed",
  "version": 1,
  "expect": "<64 hex>",
  "waitingFor": [{ "event": "APPROVE_CALL", "allowedActors": ["HUMAN"] }],
  "effects": [{ "effectId": "<id>", "kind": "call_tool" }]
}
```

- **AC-29.** Pausing happens **after** the committed step's result has been stored by the framework, and MUST NOT cause the write to run again on resume. A profile whose approval mechanism re-runs the tool body MUST pause in a separate step or tool that only reads.

  The object is for the application and its approval screen. It carries `effectId`, so a profile MUST NOT copy it into the messages the model sees. After a resume, the model gets only the fresh summary (AC-22).

### 7.2 Resuming

- **AC-30.** Resuming is only a signal to look again. The adapter ignores any decision in the resume value (such as `{"approved": true}`), reads the case, and derives `turn` afresh. If it is still `WAITING`, it pauses again.
- **AC-31.** A framework's built-in approval prompt MUST NOT be presented as a MO·WA approval. People decide through the host's own channels.

### 7.3 Carrying out an approved action

- **AC-32.** If the application itself performs the governed action, it MUST first read `mowa_get_case` and find that exact `effectId` with status `DISPATCHED`. `AWAIT_CONFIRMATION`, `REJECTED`, `FAILED_DLQ`, any other status, or a missing effect all mean do not act.
- **AC-33.** The action MUST be idempotent, keyed on `effectId`, because a resumed run can reach this point twice.
- **AC-34.** The core provides this check as one function, `effect_released(caseId, effectId)`. It is true only for `DISPATCHED`, and false when the host cannot be asked. The agent MUST NOT also hold an ungoverned tool for the same action.

---

## 8. Failures and retries

### 8.1 Refusal categories

- **AC-35.** The core maps every refusal code to one category. The original code is always kept.

| Category | Codes | What the profile does |
| --- | --- | --- |
| `FIX_CALL` | `BAD_REQUEST`, `UNKNOWN_CASE`, `NO_TRANSITION`, `PAYLOAD_REFUSED`, `INVALID_ARGUMENT`*, `INVALID_PAYLOAD`* | Lets the model correct the call, within a retry limit |
| `REREAD` | `STALE` (from the host, or from the adapter under AC-43) | Gives the model the current view so it can reconsider. Never resends the same proposal itself |
| `NEEDS_PERSON` | `UNAUTHORIZED`, `START_UNAUTHORIZED`, `GUARD_NOT_SATISFIED` | Stops trying that move and reports it |
| `NEEDS_FACTS` | `MISSING_REQUIRED_FACT`, `INVALID_FACT_STATUS`, `INVALID_FACT_VALUE`, `HOST_FACTS_INVALID` | Stops and reports. Only the host's operator can fix facts |
| `ENDED` | `SESSION_TERMINAL` | Ends the run for this case |
| `OPERATOR` | `NO_FLOW`, `HOST_ERROR`, `HOST_UNAVAILABLE`*, `HOST_INCONSISTENT`*, `UNAUTHENTICATED`*, `FORBIDDEN`*, `INCOMPATIBLE_HOST`*, **and any code not listed** | Stops and raises it to the application |

\* Created by the adapter, not the host. `source` is `ADAPTER`.

- **AC-36.** An unknown code MUST be treated as `OPERATOR`: stop, never retry.

- **AC-59.** On a remote host, the core MUST read the HTTP status and body of a failed response itself, and keep the host's `code` when there is one. `401` becomes `UNAUTHENTICATED`. `403` becomes the host's code, or `FORBIDDEN`. All are `OPERATOR`, with `source` `ADAPTER`, because no MO·WA tool answered. The Python MCP SDK 2.4.1 reports a `403` only as "Server returned an error response", which would hide a wrong token from the operator.

### 8.2 Writes whose result is lost

MCP has no idempotency key in 0.15. If a write times out, the step may or may not be recorded, and may still be recorded later.

- **AC-37.** The core MUST NOT resend `mowa_propose` or `mowa_start_case` after a request may have reached the host. This covers timeouts, dropped connections and gateway errors such as `502` and `504`.
- **AC-38.** After a lost `mowa_propose`, the core reads `mowa_get_case` and compares it with the version `v` whose hash was sent as `expect`:

| Finding | Result |
| --- | --- |
| Step `v + 1` carries the `traceparent` this call sent | `COMMITTED` |
| Step `v + 1` exists but cannot be matched | `UNKNOWN`, with the current view |
| No step after `v` | `UNKNOWN`, with the current view. The write may still arrive |
| The read fails too | `UNKNOWN`, without a view |

  A `COMMITTED` found this way carries the step as the history shows it, without `decisionHash` or effects.

  Matching on event name and actor is not enough. Another run with the same credential could have made that step with a different payload.

  Some hosts do not return `traceparent`. On those, every lost write is `UNKNOWN`. That is safe, but applications must expect it and give the operator a way to resolve it.

- **AC-39.** A lost `mowa_start_case` returns `UNKNOWN`. The core cannot identify the case, so the application decides whether to start another. An unused case may remain on the host.
- **AC-40.** The core sends a unique W3C `traceparent` in `_meta` on every write. If the application has an active trace, the core uses a new child span of it.

  An MCP SDK may set a `traceparent` of its own when tracing is on. The core's value MUST be the one sent, because the SDK's is not always unique per call.

### 8.3 What may be retried

| Situation | Reads | Writes |
| --- | --- | --- |
| Connection refused before anything was sent | Yes | Yes |
| MCP session expired (HTTP `404`, JSON-RPC `-32001`), refused before handling | Reconnect, then once | Reconnect, then once |
| `429` | After `Retry-After` | After `Retry-After`, once |
| `503` | Yes | No (`UNKNOWN`) |
| `502`, `504`, timeout or dropped connection | Yes | No (`UNKNOWN`) |
| A local host's process ended while idle | Start it again | Start it again. The core checks with a ping before each write |
| `HOST_ERROR`, `INTERNAL`, or another JSON-RPC error | No | No (`UNKNOWN`, AC-62) |
| `401`, `403` | No | No |

- **AC-41.** Reads use at most 3 attempts with exponential backoff and jitter. A framework's own retry policy MUST be disabled around write tools.
- **AC-42.** Default timeouts are 5 s to connect and 30 s per call, both configurable. The MCP handshake also uses the per-call timeout, because a local host has to start first. These are starting values, not yet checked against a production deployment. Anchoring does not justify a longer one, because commits never wait for the issuer.

### 8.4 One write at a time per case

- **AC-43.** The core MUST serialise writes to the same `caseId` within a process, and check `expect` against the last view it received while holding that lock. If they differ, it reads the case again: either the model is behind, or another program moved the case and the core is. If `expect` still differs, it returns `STALE` without sending the write.

  The lock is shared by all clients in the process that use the same host. The stored views are not, because a host may show different clients different things.

  The stored view is monotonic on `version`: a response with a lower version than the stored one never replaces it, because parallel reads can finish out of order. If a read that **started after** the stored view arrived returns a lower version, or the same version with a different `expect`, the host's history has changed. The core then reports `HOST_INCONSISTENT` (`OPERATOR`) and sends no more writes for that case.

  **Why:** in `@mowaos/mcp` 0.15.0, `AgentHost.propose` compares `expect` before it takes the case's lock. Two simultaneous proposals with the same `expect` were both recorded, as versions 1 and 2, on a move that returns to the same state. Models often issue parallel tool calls, so this can happen in practice. 0.15.1 compares `expect` under the lock and records only one.

- **AC-44.** This does not protect against a second process using the same local host. The host does, from 0.15.1. Documentation MUST name 0.15.1 as the version to use, and say what can happen on 0.15.0. The lock stays, for hosts still on 0.15.0.

### 8.5 Replay

- **AC-45.** When a framework replays a write from a checkpoint, the core sends the originally recorded `expect`. If the step was already recorded, the host answers `STALE`, and the run continues from the current view. Profiles MUST NOT refresh `expect` silently before a replayed write.
- **AC-64.** AC-45 protects against the repeated **call**, not against a model that proposes again. After `STALE`, or when it is asked again from before the write, the model has the new `expect`. It can then make the same proposal a second time, and the host records it if the flow allows it, because nothing shows that it is not a new wish. The same can happen after a crash that lost the later state. Documentation MUST say:
  - to resume from the latest saved state;
  - that going back to before a proposal can lead to a second one, which needs its own decision;
  - never to go back to before a proposal whose action has run. The second effect has a new `effectId`, so a check for each effect does not stop it.

---

## 9. Verification bundles

- **AC-46.** No profile offers bundle export as an agent tool. A bundle holds every payload and fact of a case, and the [host contract](https://github.com/mowaos/mowa-kernel/blob/v0.15.2/docs/host-contract.md) advises keeping it for people.
- **AC-47.** The core MAY offer `read_bundle(caseId)` to the application. It reads the MCP resource `mowa://case/{caseId}/bundle`. Hosts may refuse it, which returns `BUNDLE_UNAVAILABLE`, and applications MUST NOT depend on it. The Python core does not offer it in v1.
- **AC-48.** Bundles MUST NOT be stored in framework state or checkpoints, or sent to traces.
- **AC-49.** The normal route is a person exporting the record, then running `npx @mowaos/verify`.

---

## 10. State, logs and traces

- **AC-50.** Framework state holds at most this reference. The host remains the source of truth:

```json
{ "caseId": "…", "workflow": "…", "state": "…", "version": 1, "expect": "…", "turn": "WAITING" }
```

  This governs what the adapter adds. The conversation itself, including the `payloadJson` the model wrote in its tool calls, is stored by the framework under the application's own rules, and documentation MUST say so.

- **AC-51.** Allowed trace attributes: `mowa.case_id`, `mowa.workflow`, `mowa.state`, `mowa.version`, `mowa.result_hash`, `mowa.event`, `mowa.outcome`, `mowa.code`, `mowa.turn`.
- **AC-52.** Credentials, payloads, facts and effect payloads MUST NOT be logged or traced by the core.
- **AC-53.** Many frameworks trace tool arguments themselves, which would capture `payloadJson`. Each profile MUST document how to turn that off, and SHOULD turn it off for MO·WA tools where the framework allows it per tool.

---

## 11. Conformance

- **AC-54.** One set of language-neutral JSON fixtures covers schemas, payload checks, `turn`, refusal categories, summaries, handoff objects and lost writes. Every core MUST pass it unchanged.
- **AC-55.** Every core and profile also runs against a real `mowa-mcp serve` with the example flow. No live model is needed.

| # | Test | Rules |
| --- | --- | --- |
| T1 | Extra arguments `actor`, `facts`, `ctx`: refused, nothing sent | AC-11 |
| T2 | Each refused form of `payloadJson`, including a duplicate key hidden by an escape | AC-15 |
| T3 | A payload with an `actor` key commits, and the recorded actor is still the agent | AC-5, AC-17 |
| T4 | All five tools appear with flat parameters and identical descriptions | AC-8, AC-13, AC-14 |
| T5 | `turn` in every state of the example flow, with and without handoff settings | AC-25 |
| T6 | Handoff, resume with `{"approved": true}` and no real approval: pauses again | AC-30 |
| T7 | Handoff, a person approves on the host, resume: continues, with exactly one proposal recorded | AC-29, AC-30 |
| T8 | An effect that is waiting, rejected or missing: the action does not run. Confirmed: it runs once | AC-32, AC-33 |
| T9 | Two parallel proposals with the same `expect`: exactly one recorded | AC-43 |
| T10 | Response dropped after commit: `COMMITTED` if the trace matches, else `UNKNOWN`. Never two steps | AC-37, AC-38 |
| T11 | Replay from an older checkpoint: the repeated call is `STALE` and records nothing. A new proposal with the new `expect` is recorded, with an effect of its own | AC-45, AC-64 |
| T12 | A failed guard is reported as a recorded fallback | AC-20 |
| T13 | Unknown refusal code: stops, no retry | AC-36 |
| T14 | Planted secrets in the credential, payload and facts appear in no log, trace, state or model message where they are not allowed | AC-4, AC-22, AC-52 |
| T15 | A host missing a tool: `INCOMPATIBLE_HOST` before any write | AC-9 |
| T16 | The run's bundle, exported by a person, passes `@mowaos/verify` | AC-49 |
| T17 | Reads that finish out of order: the newer view is kept. A host that went back: `HOST_INCONSISTENT`, no writes | AC-43 |
| T18 | Remote host: wrong kind of token, bad token, expired session: each gives its own code, and only the expired session is retried | AC-59, 8.3 |

Tests that act as a person set `MOWA_MCP_UNATTENDED=1`. That setting is for test hosts only.

---

## 12. Languages and versions

The first core is `mowa-adapter-core`, in Python, and the first profile is `mowa-langgraph`, whose tools also serve LangChain.

- **AC-56.** The Python core supports Python 3.11 and later, and uses the official MCP SDK rather than its own protocol code.
- **AC-57.** The adapter accepts any MCP version that both the SDK and the host support. It works with record formats without naming them, because the host picks the kernel for each case.
- **AC-58.** Each release lists the host and framework versions it was tested with, in [versions.md](../versions.md). A new host minor version is supported only once section 11 passes on it.

---

## 13. What each framework spec must contain

A framework spec covers these points, and cites `AC-n` for everything else. [SPEC-ADAPTER-LANGGRAPH-01](SPEC-ADAPTER-LANGGRAPH-01.md) is the first.

1. How the application supplies the client, per run or per request (AC-4, AC-6).
2. How tools are registered with flat parameters (AC-13).
3. How `summary` and `result` are kept apart (AC-22).
4. How a run pauses and resumes without repeating a write (AC-28 to AC-30).
5. How the framework's retries, tool caching and parallel calls are handled (AC-41, AC-43).
6. What its state holds (AC-50) and how its tracing is limited (AC-53).
7. A quickstart, and any tests beyond section 11.

## Appendix A: Host changes that would help

None is required. Each would also help MCP clients that don't use these adapters.

| Change | Benefit |
| --- | --- |
| An optional `idempotencyKey` on `mowa_start_case` and `mowa_propose`, checked before `expect` | Lost writes could be resent safely, and most `UNKNOWN` results would disappear |
| Refuse unknown tool arguments, as the published schema already says | Generic MCP clients get the protection of AC-11 |
| Leave the facts file's path out of `HOST_FACTS_INVALID` | Generic MCP clients no longer show it to the model |

## Appendix B: Evidence

| Claim | How it was checked, December 2026 |
| --- | --- |
| Tool names, shapes and refusal format | Captured from a real `mowa-mcp` over stdio with the example flow. The answers of 0.15.0 to 0.15.3 are the same apart from the version |
| Unknown arguments are ignored | A proposal with an extra `actor: "HUMAN"` was recorded as the agent's, in 0.15.0 and 0.15.2 |
| The local host serves bundles to agents | Read over MCP from 0.15.0 |
| `expect` race | 60 rounds of two proposals sent together to one host over stdio: 0.15.0 recorded both in all 60, 0.15.1 in none. With one proposal from each of two or four processes, neither recorded two in 300 rounds |
| Fractions, integers beyond 2^53 and unpaired surrogates are refused by the host | Sent to 0.15.0: `BAD_REQUEST` |
| Duplicate keys resolve last-wins | [hashing-spec.md](https://github.com/mowaos/mowa-kernel/blob/v0.15.2/docs/hashing-spec.md), section 2 |
| History returns the write's `traceparent` | Python MCP SDK 2.4.1 against 0.15.0: start and proposal both returned the value sent |
| HTTP errors and session expiry over remote MCP | An HTTP endpoint on loopback, with raw requests and the Python SDK. The SDK raises `SessionNotFoundError` on expiry, and hides the code of a `403` |
| Pausing in a separate step does not repeat the write | langgraph 1.3.6: one write across two pauses and three runs |
| A confirmed effect becomes `DISPATCHED`, a rejected one `REJECTED` | Captured from a real host, with a person's decision made through its own commands |
| `HOST_FACTS_INVALID` can show the facts file's path | Same capture, 0.15.2 |
| Not checked | Remote MCP over TLS or through a production proxy, any TypeScript or .NET framework, the timeout values under load |
