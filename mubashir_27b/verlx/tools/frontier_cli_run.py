#!/usr/bin/env python3
"""Subscription-backed isolated contestant runner for the frontier arms (owner: opus, 2026-10-13).

Status: PREPARED. Plan mode only until the owner approves a run. It never uses an API key: the
Claude arms run on the claude CLI's subscription login (verified: init apiKeySource "none"), the
Astra arm on the codex CLI's ChatGPT login. --bare is deliberately NOT used: it skips keychain
reads, so its only auth is ANTHROPIC_API_KEY, i.e. separately billed API usage.

Isolation per attempt (flag sets MEASURED by probes on 2026-10-13, docs/P3_READINESS_REPORT.md):
* a fresh empty working directory with a neutral name (mktemp /tmp/c-XXXXXX), removed afterwards;
  a name such as "verlx-..." was noticed and reported by Fable 5.1, so names carry no project words;
* stdin closed; one turn; no session persistence; prompt bytes exactly as in the manifest;
* claude: --restricted --tools "" --strict-mcp-config --no-session-persistence, a neutral
  --system-prompt replacing the agentic default, fixed --effort; probe: tools [], mcp [], no
  memory, no project context; the CLI still injects environment lines (account e-mail, cwd,
  platform, date);
* codex: the supervisor's measured text-only flag set (every code, browser, network, plugin, hook
  and sub-agent feature disabled, read-only, user config and rules ignored, ephemeral); probe: no
  memories or repos; the vendor preamble (~9.5k tokens) and the generic ~/.codex/skills listing
  remain, and wait / request_user_input / a fail-closed exec stay visible as tools.

What this runner can NOT equalise (reported, never hidden; never pooled with API rows):
* the per-attempt output-token cap: neither CLI exposes max_tokens, so frontier attempts run at the
  vendor default and the token usage of each attempt is recorded instead;
* the vendor preamble (Codex) and the injected environment lines (Claude);
* refusals arrive as text, not a refusal stop reason.

Failure handling (runner schema 2, 2026-10-15; replaces the resume-only retry that lost the Astra
dev-coding-003 r4 pair in the P3 calibration pilot). A logical attempt is one (arm, item, repeat). It
resolves to exactly ONE row in generations-<arm>-r<k>.jsonl, written once, after zero or more provider
invocations. Every invocation gets a class from verlx_harness.provider_failure (SUCCESS,
PROVIDER_TIMEOUT, PROVIDER_RATE_LIMIT, PROVIDER_TEMPORARY_FAILURE, AUTHENTICATION_FAILURE,
INVALID_RESPONSE, MODEL_OUTPUT_FAILURE, LOCAL_PROCESS_FAILURE, USER_INTERRUPTION, UNKNOWN_FAILURE).
* invocations-<arm>.jsonl: fsynced start/end journal of every invocation (the durable checkpoint
  for the retry budget; every invocation, including spawn failures and interruptions, has its class
  there); provider-failures-<arm>.jsonl: every failed invocation that returned from the CLI, with
  redacted stdout/stderr tails, exit status and timestamps. Neither is ever scored.
* Transient provider failures (timeout, temporary) are retried IN-RUN with exponential backoff and
  jitter, within a budget of 1 + --provider-retries invocations per logical attempt (default 1
  retry = prereg A1.2/A2.2). A provider retry-after wins over a shorter backoff.
* A rate or usage limit is a refusal before the model ran: it does not use the budget, it is waited
  out only when the provider gives a time within --max-wait-s, otherwise the run stops (exit 4) and
  the attempt stays open for --resume. It never polls a closed window.
* Authentication failure stops the run (exit 6); a local process failure or contestant set-up
  failure (isolation breach, model substitution) stops it (exit 5); an interruption exits 130.
  The attempt stays open in each case except set-up failures, which keep their row as before.
* INVALID_RESPONSE and UNKNOWN_FAILURE are terminal: never retried (fail closed).
* A budget-exhausted or terminal failure is written as a finish "error" row, a missing measurement
  (prereg 5.1), never a wrong answer. The run exits 3 when any such row remains, 4 after
  MAX_CONSEC_PROVIDER consecutive missing attempts, 0 only when every attempt has a counted row.
* A successful row is never rewritten; --resume only drops a torn last line, invokes open attempts
  and refuses files written by runner schema 1 (the frozen P3 calibration evidence).

Records use the hf_local / frontier_run fields so tools/p2_grade.py --gen-file grades them:
  frontier_cli_run.py plan    --arm A --prompts P --manifest M --repeats R --out DIR
  frontier_cli_run.py execute (same) --approved-by TEXT [--resume]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from frontier_run import load_items, sha256_bytes  # noqa: E402  (manifest + dev-only checks)
from verlx_harness import provider_failure as pf  # noqa: E402

NEUTRAL_SYSTEM = "You are a helpful assistant."
# Environment passed to the CLI: only what it needs to run on the subscription login. Everything else
# (ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, OPENAI_API_KEY, proxies, CLAUDE_CONFIG_DIR, project
# variables) is dropped, so an attempt can never be billed to an API key (verify D10).
ENV_KEEP = ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR")
# Contestant cwd parent: the neutral VERLX_CONTEST_TMP when set (use /tmp for real runs), otherwise
# tempfile's default (verify D8: a hard-coded /tmp fails where /tmp is not writable).
CONTEST_TMP_ENV = "VERLX_CONTEST_TMP"
WALL_S = 900
MAX_CONSEC_PROVIDER = 3
RUNNER_SCHEMA = 2
SETUP_ERRORS = ("isolation check failed", "model mismatch")
SETUP_SUBCODES = ("isolation_breach", "model_mismatch")
# Retry policy defaults. PREREG_RETRIES is the one provider/infra retry of prereg A1.2 and A2.2; a
# larger --provider-retries is recorded in the plan as not prereg-compliant.
PREREG_RETRIES = 1
RETRY_BASE_S, RETRY_CAP_S, MAX_WAIT_S, MAX_RATE_WAITS = 30.0, 600.0, 900.0, 3
# Seams for tests: no real sleeping, deterministic jitter.
SLEEP = time.sleep
RNG = random.Random()
CODEX_DISABLED = ("shell_tool", "code_mode_host", "browser_use", "browser_use_external",
                  "browser_use_full_cdp_access", "computer_use", "in_app_browser", "apps", "multi_agent",
                  "goals", "hooks", "image_generation", "plugins", "remote_plugin", "plugin_sharing",
                  "sleep_tool", "multi_agent_v2", "skill_search")
ARMS = {
    "opus-5.5": {"cli": "claude", "model": "claude-opus-5-5", "effort": "high"},
    "fable-5.1": {"cli": "claude", "model": "claude-fable-5-1", "effort": "high"},
    "astra-gpt6": {"cli": "codex", "model": "gpt-6-astra", "effort": "high"},
}


def argv_for(arm: str, prompt: str, cwd: str) -> list:
    a = ARMS[arm]
    if a["cli"] == "claude":
        return ["claude", "-p", prompt, "--model", a["model"], "--restricted", "--tools", "",
                "--strict-mcp-config", "--no-session-persistence", "--system-prompt", NEUTRAL_SYSTEM,
                "--effort", a["effort"], "--output-format", "stream-json", "--verbose", "--max-turns", "1"]
    argv = ["codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
            "--ignore-rules", "-m", a["model"], "-s", "read-only", "-C", cwd,
            "-c", 'approval_policy="never"', "-c", 'web_search="disabled"', "-c", "features.multi_agent=false",
            "-c", "agents.max_threads=1", "-c", f'model_reasoning_effort="{a["effort"]}"']
    for f in CODEX_DISABLED:
        argv += ["--disable", f]
    return argv + [prompt]


def _err(cls: dict, text: str) -> str:
    """The row's error string: a known legacy text, else "<CLASS>:<subcode>[: provider message]"."""
    if text:
        return text
    return f"{cls['class']}:{cls['subcode']}" + (f": {cls['message']}" if cls.get("message") else "")


def parse_claude(lines: list, stderr: str = "", exit_code=None) -> dict:
    init, res = {}, {}
    for e in pf._events(lines):
        if e.get("type") == "system" and e.get("subtype") == "init":
            init = e
        elif e.get("type") == "result":
            res = e
    isolation = {"tools": init.get("tools"), "mcp_servers": init.get("mcp_servers"),
                 "apiKeySource": init.get("apiKeySource"), "model": init.get("model"),
                 "cli_version": init.get("claude_code_version")}
    breach = init and (init.get("tools") != [] or init.get("mcp_servers") != [] or init.get("apiKeySource") != "none")
    ok = res.get("subtype") == "success" and not res.get("is_error")
    # Fail closed (verify D9): a response is accepted only when the init event is present and positively
    # shows no tools, no MCP servers and subscription auth ("none"). A breach stops the run even when the
    # invocation also failed, because API-key auth would bill the next attempt.
    if breach or (ok and not init):
        cls = pf.outcome(pf.INVALID_RESPONSE, "isolation_breach", ["init"])
        return {"finish_reason": "error", "text": None, "isolation": isolation, "provider": cls,
                "error": "isolation check failed: init missing, or tools, MCP servers or API-key auth present"}
    if not ok:
        cls = pf.claude_error(lines, stderr, exit_code)
        return {"finish_reason": "error", "text": None, "isolation": isolation if init else None,
                "provider": cls, "error": _err(cls, "no result event" if not res else "")}
    usage = res.get("usage") or {}
    return {"finish_reason": "stop", "text": res.get("result"), "provider": pf.outcome(pf.SUCCESS, "result"),
            "n_prompt_tokens": usage.get("input_tokens"), "n_output_tokens": usage.get("output_tokens"),
            "isolation": isolation, "usage": usage, "est_usd_list": res.get("total_cost_usd")}


def parse_codex(lines: list, stderr: str = "", exit_code=None) -> dict:
    s = pf.codex_stream(lines)
    if s["tools"]:                                  # any tool item breaks isolation (verify D12)
        return {"finish_reason": "error", "text": None, "isolation": {"tool_items": s["tools"]},
                "provider": pf.outcome(pf.INVALID_RESPONSE, "isolation_breach", ["tool-item"]),
                "error": f"isolation check failed: tool items {sorted(set(s['tools']))[:5]}"}
    if not s["ok"]:
        cls = pf.codex_error(lines, stderr, exit_code)
        last = s["failed"] or (s["notices"][-1] if s["notices"] else None)
        return {"finish_reason": "error", "text": None, "provider": cls, "provider_notices": s["notices"][-5:],
                "error": json.dumps({"type": "turn.failed" if s["failed"] else "error", "message": pf.redact(last)[-300:]})
                if last else _err(cls, "no agent message" if s["completed"] else "")}
    u = s["usage"]
    return {"finish_reason": "stop", "text": s["text"], "n_prompt_tokens": u.get("input_tokens"),
            "n_output_tokens": u.get("output_tokens"), "usage": u, "isolation": {"tool_items": []},
            "provider": pf.outcome(pf.SUCCESS, "turn.completed"), "provider_notices": s["notices"][-5:]}


def cli_env() -> dict:
    return {k: os.environ[k] for k in ENV_KEEP if k in os.environ}


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _text(x) -> str:
    return x.decode("utf-8", "replace") if isinstance(x, bytes) else (x or "")


def one_attempt(arm: str, it: dict, rep: int, runner=subprocess.run) -> dict:
    """ONE provider invocation. Raises OSError when the CLI cannot be spawned and KeyboardInterrupt when
    interrupted; both are classified by the caller. Raw streams are kept (redacted) only on failure."""
    cli = ARMS[arm]["cli"]
    cwd = tempfile.mkdtemp(prefix="c-", dir=os.environ.get(CONTEST_TMP_ENV) or None)
    t0, started = time.monotonic(), now_iso()
    argv = argv_for(arm, it["prompt"], cwd)
    try:
        cp = runner(argv, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=WALL_S,
                    env=cli_env())
        out, err = _text(cp.stdout), _text(getattr(cp, "stderr", ""))
        lines = out.splitlines()
        rec = (parse_claude if cli == "claude" else parse_codex)(lines, err, cp.returncode)
        got_model = (rec.get("isolation") or {}).get("model")
        if rec["finish_reason"] != "error" and got_model is not None and got_model != ARMS[arm]["model"]:
            # A vendor-side substitution is never scored under the requested arm (verify D11).
            rec = {"finish_reason": "error", "text": None, "isolation": rec.get("isolation"),
                   "provider": pf.outcome(pf.INVALID_RESPONSE, "model_mismatch", ["init.model"]),
                   "error": f"model mismatch: requested {ARMS[arm]['model']}, got {got_model}"}
        rec["exit_code"] = cp.returncode
        rec["raw_sha256"] = sha256_bytes(out.encode())
    except subprocess.TimeoutExpired as exc:
        out, err = _text(exc.stdout), _text(exc.stderr)
        cls = pf.wall_timeout(cli, out.splitlines(), WALL_S)
        model = cls["class"] == pf.MODEL_OUTPUT_FAILURE
        rec = {"finish_reason": "timeout" if model else "error", "text": "" if model else None, "provider": cls,
               "error": f"wall {WALL_S}s" if model else _err(cls, ""), "exit_code": None,
               "raw_sha256": sha256_bytes(out.encode())}
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
    wall = round(time.monotonic() - t0, 2)
    cls = rec["provider"]
    meta = {"interface": f"subscription-cli:{cli}", "model_requested": ARMS[arm]["model"],
            "effort": ARMS[arm]["effort"], "isolation": rec.get("isolation"), "usage": rec.get("usage"),
            "est_usd_list": rec.get("est_usd_list"), "exit_code": rec.get("exit_code"),
            "raw_sha256": rec.get("raw_sha256"), "token_cap": "vendor default (CLI exposes none)",
            "runner_schema": RUNNER_SCHEMA, "failure_class": cls["class"], "failure_subcode": cls["subcode"],
            "retryable": cls["retryable"], "retry_after_s": cls["retry_after_s"],
            "failure_evidence": cls["evidence"], "provider_notices": [pf.redact(n)[:300] for n in
                                                                     rec.get("provider_notices") or []],
            "started_at": started, "ended_at": now_iso()}
    if cls["class"] != pf.SUCCESS:
        meta["stdout_tail"], meta["stderr_tail"] = pf.tail(out), pf.tail(err)
    return {"item_id": it["item_id"], "area": it["area"], "repeat": rep, "arm": arm,
            "finish_reason": rec["finish_reason"], "text": rec.get("text"),
            "n_prompt_tokens": rec.get("n_prompt_tokens"), "n_output_tokens": rec.get("n_output_tokens"),
            "error": rec.get("error"), "wall_s": wall, "meta": meta,
            "prompt_sha256": hashlib.sha256(it["prompt"].encode()).hexdigest(), "item_digest": it.get("item_digest")}


def is_provider_failure(row: dict) -> bool:
    """A missing measurement row that is not a contestant set-up failure (schema 1 and 2 rows)."""
    return row.get("finish_reason") == "error" and not str(row.get("error") or "").startswith(SETUP_ERRORS)


def row_class(row: dict) -> dict:
    return pf.classify_legacy_row(row)


def backoff_s(k: int, base: float, cap: float, retry_after=None) -> float:
    """Wait before provider retry k (1-based): capped exponential with equal jitter, never shorter than
    a provider-given retry-after."""
    d = min(cap, base * (2 ** (k - 1)))
    d = d * (0.5 + 0.5 * RNG.random())
    return round(max(d, float(retry_after or 0.0)), 3)


# ---------------------------------------------------------------- durable files
def write_row(fh, row: dict) -> None:
    fh.write(json.dumps(row) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as fh:
        write_row(fh, row)


def _scan(path: Path) -> tuple:
    """(rows, good_len): rows of the file and the byte length of its intact prefix. Every row is written
    as one line ending in a newline, so a final line without its newline, or a final line that does not
    parse, is a torn write and lies after good_len. An unreadable line anywhere else is corruption."""
    raw = path.read_bytes()
    chunks = raw.split(b"\n")
    rows, pos = [], 0
    for i, ch in enumerate(chunks):
        complete = i < len(chunks) - 1
        final = i == len(chunks) - 1 or (i == len(chunks) - 2 and chunks[-1] == b"")
        if ch.strip():
            try:
                if not complete:
                    raise ValueError("no newline")
                rows.append(json.loads(ch))
            except ValueError:
                if final:
                    return rows, pos
                raise SystemExit(f"resume: unreadable row {i + 1} in {path}")
        pos += len(ch) + (1 if complete else 0)
    return rows, len(raw)


def _complete_lines(path: Path) -> tuple:
    rows, good = _scan(path)
    return rows, good != path.stat().st_size


def load_done(path: Path, items: list) -> dict:
    """Complete rows of an interrupted attempts file by item_id; a torn last line is dropped."""
    want = {it["item_id"]: hashlib.sha256(it["prompt"].encode()).hexdigest() for it in items}
    rows, _ = _scan(path)
    done = {}
    for n, row in enumerate(rows):
        if want.get(row.get("item_id")) != row.get("prompt_sha256") or row["item_id"] in done:
            raise SystemExit(f"resume: row {n + 1} in {path} does not belong to this run")
        done[row["item_id"]] = row
    return done


def truncate_torn(path: Path) -> None:
    """Drop a torn final line in place; every complete row stays byte-identical (never re-serialised)."""
    _, good = _scan(path)
    if good != path.stat().st_size:
        with open(path, "r+b") as fh:
            fh.truncate(good)
            fh.flush()
            os.fsync(fh.fileno())


def last_failure(side: Path, key) -> dict | None:
    """Most recent failed-invocation record of one logical attempt from the sidecar."""
    if not side.exists():
        return None
    rows, _ = _scan(side)
    got = [r for r in rows if (r.get("item_id"), r.get("repeat")) == key]
    return got[-1] if got else None


class Journal:
    """invocations-<arm>.jsonl: start/end events per provider invocation, fsynced. The retry budget of a
    logical attempt is recomputed from it after any interruption, so restarts never reset the budget."""

    def __init__(self, path: Path):
        self.path = path
        self.hist = {}            # (item_id, repeat) -> list of end events
        self.open = {}            # (item_id, repeat) -> start event without an end
        self.last_n = {}
        if path.exists():
            truncate_torn(path)
            rows, _ = _complete_lines(path)
            for e in rows:
                key = (e["item_id"], e["repeat"])
                self.last_n[key] = max(self.last_n.get(key, 0), e["invocation"])
                if e["event"] == "start":
                    self.open[key] = e
                else:
                    self.open.pop(key, None)
                    self.hist.setdefault(key, []).append(e)

    def budget_used(self, key) -> int:
        return sum(1 for e in self.hist.get(key, []) if e["class"] in pf.BUDGETED)

    def start(self, arm, key) -> int:
        n = self.last_n.get(key, 0) + 1
        self.last_n[key] = n
        ev = {"event": "start", "arm": arm, "item_id": key[0], "repeat": key[1], "invocation": n, "ts": now_iso()}
        append_jsonl(self.path, ev)
        self.open[key] = ev
        return n

    def end(self, arm, key, n, cls: dict, **extra) -> None:
        ev = {"event": "end", "arm": arm, "item_id": key[0], "repeat": key[1], "invocation": n, "ts": now_iso(),
              "class": cls["class"], "subcode": cls["subcode"], "budgeted": cls["class"] in pf.BUDGETED, **extra}
        append_jsonl(self.path, ev)
        self.open.pop(key, None)
        self.hist.setdefault(key, []).append(ev)

    def close_dangling(self, arm, key, side: Path | None = None) -> None:
        """A start with no end. If the sidecar already holds that invocation's record, its output WAS seen
        and classified before the runner died (review J1): end it with that class, so a budgeted failure
        keeps using the budget. Otherwise the output was never seen: a local failure that does not use the
        budget (an unseen output cannot select a result), marked as possibly having reached the model."""
        if key not in self.open:
            return
        n = self.open[key]["invocation"]
        rec = None
        if side is not None and side.exists():
            rows, _ = _scan(side)
            rec = next((r for r in reversed(rows) if (r.get("item_id"), r.get("repeat")) == key
                        and (r.get("meta") or {}).get("invocation") == n), None)
        if rec is not None:
            m = rec["meta"]
            cls = pf.outcome(m["failure_class"], m.get("failure_subcode") or "recorded", ["sidecar"],
                             retry_after_s=m.get("retry_after_s"))
            self.end(arm, key, n, cls, recovered_at_resume=True, from_sidecar=True)
        else:
            self.end(arm, key, n, pf.outcome(pf.LOCAL_PROCESS_FAILURE, "runner_died_mid_invocation",
                                             ["journal:start-without-end"]),
                     recovered_at_resume=True, model_may_have_run=True)


class Stop(Exception):
    def __init__(self, code: int, why: str):
        super().__init__(why)
        self.code, self.why = code, why


def run_logical_attempt(arm, it, rep, gfh, journal: Journal, side: Path, policy: dict) -> dict:
    """Invoke until the logical attempt resolves to one row (returned, already written) or raise Stop."""
    key = (it["item_id"], rep)
    journal.close_dangling(arm, key, side)
    rate_waits_here = 0
    while True:
        used = journal.budget_used(key)
        if used >= policy["max_invocations"]:
            # The journal already shows the whole budget spent (for instance a resume with a smaller
            # --provider-retries): close the attempt from its last recorded failure, invoke nothing.
            row = last_failure(side, key)
            if row is None:
                raise Stop(5, f"{key}: journal shows {used} provider invocations but no failure record")
            row = {k: v for k, v in row.items() if k != "sidecar_note"}
            row["finish_reason"], row["text"] = "error", None
            row["meta"] = {**row.get("meta", {}), "terminal_note": "retry budget exhausted before resume",
                           "provider_invocations": used}
            write_row(gfh, row)
            return row
        n = journal.start(arm, key)
        try:
            row = one_attempt(arm, it, rep)
        except KeyboardInterrupt:
            journal.end(arm, key, n, pf.outcome(pf.USER_INTERRUPTION, "keyboard_interrupt", ["KeyboardInterrupt"]))
            raise Stop(130, "interrupted by the operator; resume with --resume")
        except OSError as e:
            cls = pf.outcome(pf.LOCAL_PROCESS_FAILURE, "spawn_failed", [type(e).__name__], message=str(e))
            journal.end(arm, key, n, cls)
            raise Stop(5, f"local process failure: {type(e).__name__}: {e}")
        cls = row_class(row)
        meta = row.setdefault("meta", {})
        meta.setdefault("runner_schema", RUNNER_SCHEMA)
        meta.setdefault("failure_class", cls["class"])
        meta.setdefault("failure_subcode", cls["subcode"])
        c = cls["class"]
        attempt_id = f"{arm}:{it['item_id']}:r{rep}"
        meta.update({"attempt_id": attempt_id, "invocation": n,
                     "provider_invocations": used + (1 if c in pf.BUDGETED else 0),
                     "retry_policy": {k: policy[k] for k in ("max_invocations", "base_s", "cap_s", "max_wait_s")}})

        def failed_invocation(note):
            append_jsonl(side, {**row, "sidecar_note": note})

        def terminal(note=None):
            if note:
                meta["terminal_note"] = note
            write_row(gfh, row)                       # the one row of this logical attempt, before the journal
            if c != pf.SUCCESS:
                failed_invocation("terminal")
            journal.end(arm, key, n, cls, terminal=True)
            return row

        if c in (pf.SUCCESS, pf.MODEL_OUTPUT_FAILURE):
            return terminal()
        if c == pf.INVALID_RESPONSE and cls["subcode"] in SETUP_SUBCODES:
            terminal()
            raise Stop(5, f"contestant set-up failure: {row.get('error')}")
        if c in (pf.AUTHENTICATION_FAILURE, pf.LOCAL_PROCESS_FAILURE, pf.USER_INTERRUPTION):
            failed_invocation("attempt left open")
            journal.end(arm, key, n, cls)
            code = {pf.AUTHENTICATION_FAILURE: 6, pf.LOCAL_PROCESS_FAILURE: 5, pf.USER_INTERRUPTION: 130}[c]
            raise Stop(code, f"{c} ({cls['subcode']}): fix it, then --resume; this attempt stays open")
        if c == pf.PROVIDER_RATE_LIMIT:
            failed_invocation("rate limited; not a model invocation")
            ra = cls["retry_after_s"]
            waits = not (ra is None or ra > policy["max_wait_s"] or rate_waits_here >= policy["max_rate_waits"])
            wait = backoff_s(rate_waits_here + 1, policy["base_s"], policy["cap_s"], ra) if waits else None
            journal.end(arm, key, n, cls, wait_s=wait, pre_generation_verified="rate_limit_info:rejected"
                        in cls["evidence"])
            if not waits:
                raise Stop(4, f"provider rate/usage limit ({cls['subcode']}, retry-after "
                              f"{'unknown' if ra is None else round(ra)}s); resume with --resume after it resets")
            rate_waits_here += 1
            SLEEP(wait)
            continue
        if c in (pf.PROVIDER_TIMEOUT, pf.PROVIDER_TEMPORARY_FAILURE) and used + 1 < policy["max_invocations"]:
            failed_invocation("retried")
            wait = backoff_s(used + 1, policy["base_s"], policy["cap_s"], cls["retry_after_s"])
            journal.end(arm, key, n, cls, retry=True, wait_s=wait)
            print(f"[{arm} r{rep}] {it['item_id']} {c} ({cls['subcode']}); retry in {wait}s", flush=True)
            SLEEP(wait)
            continue
        # Budget exhausted, INVALID_RESPONSE or UNKNOWN_FAILURE: a missing measurement, never a wrong answer.
        row["finish_reason"], row["text"] = "error", None
        return terminal("retry budget exhausted" if c in pf.RETRYABLE else "not retryable")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["plan", "execute"])
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--approved-by", default="")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted execute in --out")
    ap.add_argument("--provider-retries", type=int, default=PREREG_RETRIES,
                    help="retries per logical attempt after a transient provider failure (prereg: 1)")
    ap.add_argument("--retry-base-s", type=float, default=RETRY_BASE_S)
    ap.add_argument("--retry-cap-s", type=float, default=RETRY_CAP_S)
    ap.add_argument("--max-wait-s", type=float, default=MAX_WAIT_S,
                    help="longest provider retry-after the run waits out; longer stops the run (exit 4)")
    a = ap.parse_args(argv)
    if not 0 <= a.provider_retries <= 5 or a.retry_base_s < 0 or a.retry_cap_s < a.retry_base_s:
        raise SystemExit("retry policy out of range: 0 <= --provider-retries <= 5, 0 <= base <= cap")
    policy = {"max_invocations": 1 + a.provider_retries, "base_s": a.retry_base_s, "cap_s": a.retry_cap_s,
              "max_wait_s": a.max_wait_s, "max_rate_waits": MAX_RATE_WAITS,
              "prereg_compliant": a.provider_retries <= PREREG_RETRIES}
    items = load_items(Path(a.prompts), Path(a.manifest))      # refuses non-dev items and digest mismatches
    out = Path(a.out)
    # Validate before ANY write (review M1): an --out holding runner schema 1 output is frozen evidence,
    # in plan mode as well; nothing in it, the plan file included, is ever rewritten.
    for gp in sorted(out.glob(f"generations-{a.arm}-r*.jsonl")) if out.is_dir() else []:
        rows, _ = _scan(gp)
        legacy = [r for r in rows if (r.get("meta") or {}).get("runner_schema") != RUNNER_SCHEMA]
        if legacy:
            raise SystemExit(f"refused: {gp} has {len(legacy)} row(s) from runner schema 1; that output is frozen "
                             "evidence and is never rewritten or extended")
    out.mkdir(parents=True, exist_ok=True)
    plan = {"arm": a.arm, "interface": f"subscription-cli:{ARMS[a.arm]['cli']}", "items": len(items),
            "repeats": a.repeats, "attempts": len(items) * a.repeats,
            "argv_template": argv_for(a.arm, "<item prompt>", "/tmp/c-XXXXXX"),
            "prompts_sha256": sha256_bytes(Path(a.prompts).read_bytes()), "billing": "subscription login only",
            "runner_schema": RUNNER_SCHEMA, "retry_policy": policy, "status": "PLAN ONLY - nothing executed"}
    plan_path = out / f"plan-{a.arm}.json"
    if not (a.mode == "execute" and a.resume and plan_path.exists()):
        plan_path.write_text(json.dumps(plan, indent=1))          # a resumed run keeps its original plan
    print(json.dumps(plan, indent=1))
    if a.mode == "plan":
        return 0
    if not a.approved_by.strip():
        raise SystemExit("execute needs --approved-by (owner approval of this frontier run)")
    journal_path, side = out / f"invocations-{a.arm}.jsonl", out / f"provider-failures-{a.arm}.jsonl"
    gens = [out / f"generations-{a.arm}-r{rep}.jsonl" for rep in range(1, a.repeats + 1)]
    existing = [gp for gp in gens if gp.exists()]
    if (existing or journal_path.exists()) and not a.resume:
        raise SystemExit(f"{(existing or [journal_path])[0]} exists: pass --resume to continue it "
                         "(never re-run a finished attempt)")
    for gp in existing:                               # validate everything before touching anything
        load_done(gp, items)
    try:
        if side.exists():
            truncate_torn(side)                       # review S1: a torn sidecar line never swallows the next
        journal = Journal(journal_path)
        return _execute(a, items, gens, journal, side, policy)
    except KeyboardInterrupt:                       # e.g. during a backoff wait; every write is complete
        print("STOP: interrupted by the operator; resume with --resume", file=sys.stderr)
        return 130
    except OSError as e:                            # review D2: a durable write failed (disk full, permissions)
        print(f"STOP: local process failure writing run files: {type(e).__name__}: {e}; fix it, then --resume",
              file=sys.stderr)
        return 5


def _execute(a, items, gens, journal, side, policy) -> int:
    consec, missing, stop = 0, [], None
    for rep, gp in enumerate(gens, start=1):
        done = {}
        if gp.exists():
            truncate_torn(gp)
            done = load_done(gp, items)
            missing += [(r["item_id"], rep) for r in done.values() if r["finish_reason"] == "error"]
        with open(gp, "a") as fh:
            for it in items:
                if it["item_id"] in done:
                    continue
                try:
                    row = run_logical_attempt(a.arm, it, rep, fh, journal, side, policy)
                except Stop as s:
                    stop = s
                    break
                m = row["meta"]
                print(f"[{a.arm} r{rep}] {row['item_id']} {row['finish_reason']} out={row['n_output_tokens']} "
                      f"{row['wall_s']}s class={m.get('failure_class')} inv={m.get('provider_invocations')}",
                      flush=True)
                if row["finish_reason"] == "error":
                    missing.append((row["item_id"], rep))
                    consec += 1
                else:
                    consec = 0
                if consec >= MAX_CONSEC_PROVIDER:
                    stop = Stop(4, f"{consec} consecutive missing attempts (last: {row['error']}); resume later "
                                   "with --resume")
                    break
        if stop:
            break
    if missing:
        print(f"SUMMARY: {len(missing)} attempt(s) ended as missing measurements (not scored): "
              f"{missing[:10]}", file=sys.stderr)
    if stop:
        print(f"STOP: {stop.why}", file=sys.stderr)
        return stop.code
    return 3 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
