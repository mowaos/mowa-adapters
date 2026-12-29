# Shared fixtures

Every core, in every language, must pass these files unchanged.

| File | Checks |
| --- | --- |
| `tools.json` | The five tools: names, descriptions and input schemas |
| `arguments.json` | Which tool arguments are accepted |
| `payloads.json` | Which `payloadJson` texts are accepted, and why the others are not |
| `turn.json` | Whose turn it is |
| `refusals.json` | How each refusal code is handled |
| `summaries.json` | What the model sees |
| `handoff.json` | What state may hold about a case, and what a paused run hands over |
| `lost-writes.json` | What is reported when the answer to a write is lost |
| `host/<version>.json` | Answers captured from the real host. Written by `tests/host/capture.mjs`; do not edit |
| `schemas/` | The shape of those answers |

In captured answers, ids, hashes and times are placeholders of the same form.
