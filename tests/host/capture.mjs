// Runs the pinned host on its example flow, as an agent over MCP and as a person through the
// CLI, and records what it answers in fixtures/host/<version>.json.
//
//   node tests/host/capture.mjs           write the file
//   node tests/host/capture.mjs --check   compare with the file; exit 1 on any difference
//
// Ids, hashes and times differ on every run, so they are replaced by stable placeholders of
// the same form. Everything lives in a temporary folder that is removed at the end.
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const pkgRoot = join(here, "node_modules", "@mowaos", "mcp");
const { version } = JSON.parse(readFileSync(join(pkgRoot, "package.json"), "utf8"));
const cli = join(pkgRoot, "dist", "cli.js");
const flow = join(pkgRoot, "examples", "tool-guardrail.flow.json");
const target = resolve(here, "../../fixtures/host", `${version}.json`);
const payloads = JSON.parse(readFileSync(resolve(here, "../../fixtures/payloads.json"), "utf8")).cases;

const dir = mkdtempSync(join(tmpdir(), "mowa-adapters-host-"));
const db = join(dir, "case.db");
const facts = join(dir, "facts.json");
// MOWA_MCP_UNATTENDED lets a script act as the person. For test hosts only.
const env = { PATH: process.env.PATH, HOME: dir, NO_COLOR: "1", MOWA_MCP_UNATTENDED: "1" };
const setFacts = (f) => writeFileSync(facts, typeof f === "string" ? f : JSON.stringify(f));
const person = (...args) => execFileSync(process.execPath, [cli, ...args, "--db", db], { encoding: "utf8", env, stdio: ["ignore", "pipe", "pipe"] });
const act = (caseId, event) => person("act", caseId, event, "--as", "HUMAN", "--id", "reviewer", "--facts", facts);

function connect() {
  const child = spawn(process.execPath, [cli, "serve", "--flow", flow, "--facts", facts, "--db", db, "--allow-same-user"], { env, stdio: ["pipe", "pipe", "ignore"] });
  const waiting = new Map();
  let buffer = "";
  let next = 1;
  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (chunk) => {
    buffer += chunk;
    for (let nl; (nl = buffer.indexOf("\n")) >= 0; buffer = buffer.slice(nl + 1)) {
      const msg = JSON.parse(buffer.slice(0, nl));
      waiting.get(msg.id)?.(msg);
      waiting.delete(msg.id);
    }
  });
  const write = (m) => child.stdin.write(JSON.stringify({ jsonrpc: "2.0", ...m }) + "\n");
  const send = (method, params = {}) =>
    new Promise((ok, fail) => {
      const id = next++;
      const timer = setTimeout(() => fail(new Error(`no answer to ${method}`)), 15_000);
      waiting.set(id, (m) => (clearTimeout(timer), m.error ? fail(new Error(JSON.stringify(m.error))) : ok(m.result)));
      write({ id, method, params });
    });
  return { send, notify: (method) => write({ method }), close: () => new Promise((r) => (child.on("exit", r), child.stdin.end())) };
}

/** Replaces ids, hashes and times by placeholders, the same one for the same value. */
function stabilise(value) {
  const seen = new Map();
  const name = (kind, raw, make) => {
    const key = `${kind}:${raw}`;
    if (!seen.has(key)) seen.set(key, make([...seen.keys()].filter((k) => k.startsWith(`${kind}:`)).length + 1));
    return seen.get(key);
  };
  const text = (s) =>
    s
      .replaceAll(dir, "/tmp/host")
      .replace(/\b[0-9a-f]{64}\b/g, (h) => name("hash", h, (n) => n.toString(16).padStart(64, "0")))
      .replace(/\b[0-9a-f]{32}\b/g, (h) => name("effect", h, (n) => n.toString(16).padStart(32, "e")))
      .replace(/\bcase-[0-9a-f]{12}\b/g, (c) => name("case", c, (n) => `case-${n.toString(16).padStart(12, "0")}`));
  const walk = (v) => {
    if (typeof v === "string") return text(v);
    if (Array.isArray(v)) return v.map(walk);
    if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, k === "at" ? 1_700_000_000_000 + v.version : walk(x)]));
    return v;
  };
  return walk(value);
}

const PASS = { "policy:allowlist": "PASS", "policy:budget": "PASS" };
const TRACE = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";

async function capture() {
  const calls = {};
  setFacts(PASS);
  const mcp = connect();
  try {
    await mcp.send("initialize", { protocolVersion: "2025-11-25", capabilities: {}, clientInfo: { name: "fixture-agent", version: "1" } });
    mcp.notify("notifications/initialized");
    const { tools } = await mcp.send("tools/list");
    const call = async (label, tool, args = {}, meta) => {
      const result = await mcp.send("tools/call", { name: tool, arguments: args, ...(meta ? { _meta: meta } : {}) });
      if (label) {
        if (calls[label]) throw new Error(`duplicate label ${label}`);
        calls[label] = { tool, arguments: args, result };
      }
      return result.structuredContent;
    };

    // Every state of the example flow, every kind of effect outcome, and the case's end.
    const start = await call("start", "mowa_start_case", { payload: { note: "fixture" } }, { traceparent: TRACE });
    const caseId = start.case.caseId;
    const propose = (label, event, extra = {}) => call(label, "mowa_propose", { caseId, event, ...extra });
    await call("actions.waiting", "mowa_list_actions", { caseId });
    setFacts({ ...PASS, "policy:budget": "FAIL" });
    await propose("propose.guard_failed", "PROPOSE_TOOL_CALL", { payload: { tool: "web_search" }, expect: start.case.expect });
    await call("actions.blocked", "mowa_list_actions", { caseId });
    setFacts(PASS);
    act(caseId, "DISMISS");
    await call("actions.waiting_with_old_effect", "mowa_list_actions", { caseId });
    const proposed = await propose("propose.committed", "PROPOSE_TOOL_CALL", { payload: { tool: "web_search" } });
    await call("actions.proposed", "mowa_list_actions", { caseId });
    await propose("refused.UNAUTHORIZED", "APPROVE_CALL");
    await propose("refused.NO_TRANSITION", "REPORT_RESULT");
    await propose("refused.STALE", "WITHDRAW", { expect: start.case.expect });
    await propose("refused.BAD_REQUEST", "WITHDRAW", { payload: { amount: 1.5 }, expect: proposed.case.expect });
    act(caseId, "APPROVE_CALL");
    const executed = await call("actions.executed_effect_waiting", "mowa_list_actions", { caseId });
    const effect = () => executed.awaitingConfirmation.find((e) => e.kind === "call_tool").effectId;
    await call("case.effect_waiting", "mowa_get_case", { caseId });
    person("confirm", effect());
    await call("actions.executed_effect_confirmed", "mowa_list_actions", { caseId });
    await call("case.effect_confirmed", "mowa_get_case", { caseId });
    await propose("propose.report_result", "REPORT_RESULT", { payload: { ok: true } });
    act(caseId, "CLOSE");
    await call("actions.closed", "mowa_list_actions", { caseId });
    await propose("refused.SESSION_TERMINAL", "PROPOSE_TOOL_CALL");
    await call("refused.UNKNOWN_CASE", "mowa_list_actions", { caseId: "case-missing" });

    // A second case: the person rejects the effect.
    const second = (await call(null, "mowa_start_case")).case.caseId;
    await call(null, "mowa_propose", { caseId: second, event: "PROPOSE_TOOL_CALL" });
    act(second, "APPROVE_CALL");
    const view = await call(null, "mowa_list_actions", { caseId: second });
    person("reject", view.awaitingConfirmation.find((e) => e.kind === "call_tool").effectId, "--reason", "not needed");
    await call("case.effect_rejected", "mowa_get_case", { caseId: second });

    // Facts that are missing or wrong.
    const third = (await call(null, "mowa_start_case")).case.caseId;
    const withFacts = async (label, f) => (setFacts(f), call(label, "mowa_propose", { caseId: third, event: "PROPOSE_TOOL_CALL" }));
    await withFacts("refused.INVALID_FACT_STATUS", { ...PASS, "policy:budget": "MAYBE" });
    await withFacts("refused.HOST_FACTS_INVALID", "[]");
    setFacts(PASS);
    await call("cases", "mowa_list_cases", { limit: 3 });

    // Payload fixtures: what the core accepts, the host must accept and record.
    for (const c of payloads.filter((p) => p.payload !== undefined)) {
      const r = await call(null, "mowa_start_case", { payload: c.payload });
      if (!r.ok) throw new Error(`the host refuses payload fixture '${c.name}': ${r.code} ${r.message}`);
    }
    return stabilise({ host: "@mowaos/mcp", version, flow: "examples/tool-guardrail.flow.json", tools, calls });
  } finally {
    await mcp.close();
  }
}

try {
  const text = JSON.stringify(await capture(), null, 2) + "\n";
  if (!process.argv.includes("--check")) {
    writeFileSync(target, text);
    console.log(`wrote ${target}`);
  } else if (!existsSync(target) || readFileSync(target, "utf8") !== text) {
    console.error(`${target} differs from what the host answers now. Run without --check and review the diff.`);
    process.exitCode = 1;
  } else console.log("the host answers as captured");
} finally {
  rmSync(dir, { recursive: true, force: true });
}
