#!/usr/bin/env python3
"""Isolated frontier-arm runner for VERL-X dev prompts (owner: opus, 2026-10-12).

Status: PREPARED. Dry-run only until the owner approves spend. No API call has been made.

Isolation: each item is one Messages API request whose only content is the item prompt from
the manifest-checked prompts file: no system prompt, no tools, no files, no prior turns, no
repo, memory or mailbox. A local CLI (claude -p, codex) is NOT used, because it can read
~/.claude memory and the working tree (docs/FRONTIER_PROTOCOL.md section 4).

Deliberate departures from SDK defaults, each a measurement decision:
* no server-side refusal fallback: a fallback silently swaps the contestant model, so a
  refusal is recorded as finish_reason "refusal" and graded as a failure;
* no temperature: Claude Opus 5.5 and Fable 5.1 reject sampling parameters, and thinking
  cannot be disabled on either, so frontier arms are not greedy. Reliability is reported as
  agreement across repeats, not token identity (ULTRON: greedy, thinking off);
* max_tokens covers thinking plus answer on these models; it is a required flag so the
  parity choice against ULTRON's 4096 visible tokens is explicit in every plan.

Modes:
  frontier_run.py plan    --arm A --prompts P --manifest M --max-tokens N [--repeats R] --out DIR
  frontier_run.py execute (same) --approved-by TEXT --max-usd X
execute refuses unless the worst-case cost of the whole plan is at most --max-usd, and stops
before any request that could push measured spend above it. The anthropic SDK is imported
only in execute mode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

# USD per million tokens (claude-api skill table, cached 2026-10-06). ESTIMATE until billed.
ARMS = {
    "opus-5.5": {"model": "claude-opus-5-5", "in": 4.00, "out": 20.00},
    "fable-5.1": {"model": "claude-fable-5-1", "in": 10.00, "out": 50.00},
}
CHARS_PER_TOKEN = 3.0        # conservative (over-counts input) for the worst-case bound


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_items(prompts: Path, manifest: Path) -> list:
    raw = prompts.read_bytes()
    m = json.loads(manifest.read_text())
    want = m["prompts_sha256"]
    if sha256_bytes(raw) != want:
        raise SystemExit(f"prompts sha256 {sha256_bytes(raw)[:12]} != manifest {want[:12]}: refusing")
    items = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    for it in items:
        if not str(it.get("item_id", "")).startswith("dev-"):
            raise SystemExit(f"{it.get('item_id')}: only dev items may be run here; final items are sealed")
        # Per-item checks as in hf_local.load_prompts (fable F21), when the export carries them.
        if "prompt_sha256" in it and sha256_bytes(it["prompt"].encode()) != it["prompt_sha256"]:
            raise SystemExit(f"{it['item_id']}: prompt digest mismatch: refusing")
    if "items" in m:
        order = [e["item_id"] for e in m["items"]]
        if [it["item_id"] for it in items] != order:
            raise SystemExit("prompt item order differs from the manifest: refusing")
        for it, e in zip(items, m["items"]):
            for k in ("prompt_sha256", "item_digest"):
                if k in e and it.get(k) != e[k]:
                    raise SystemExit(f"{it['item_id']}: {k} differs from the manifest: refusing")
    return items


def worst_case_usd(items: list, arm: dict, max_tokens: int, repeats: int) -> float:
    tin = sum(len(it["prompt"]) / CHARS_PER_TOKEN for it in items)
    return repeats * (tin * arm["in"] + len(items) * max_tokens * arm["out"]) / 1e6


WALL_S = 900                 # per-attempt wall (prereg section 6); an SDK timeout is finish "timeout"


def request_kwargs(arm: dict, max_tokens: int, effort: str, prompt: str) -> dict:
    """The single place the request is built; plan() logs it, execute() sends it (fable F22)."""
    return {"model": arm["model"], "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}], "output_config": {"effort": effort}}


def plan(a) -> dict:
    items = load_items(Path(a.prompts), Path(a.manifest))
    arm = ARMS[a.arm]
    shape = request_kwargs(arm, a.max_tokens, a.effort, "<item prompt>")
    return {
        "request_kwargs": shape, "per_attempt_wall_s": WALL_S,
        "arm": a.arm, "model": arm["model"], "items": len(items), "repeats": a.repeats,
        "max_tokens": a.max_tokens, "effort": a.effort,
        "prompts_sha256": sha256_bytes(Path(a.prompts).read_bytes()),
        "price_usd_per_mtok": {"in": arm["in"], "out": arm["out"]},
        "worst_case_usd": round(worst_case_usd(items, arm, a.max_tokens, a.repeats), 2),
        "request_shape": {"system": None, "tools": None, "temperature": None, "fallbacks": None,
                          "messages": "[{role: user, content: <item prompt>}]",
                          "output_config": {"effort": a.effort}},
        "status": "PLAN ONLY - no request sent",
    }


def record(it, rep, text, finish, usage, wall, msg_id, model, error=None) -> dict:
    """Same fields as the hf_local generations so p2_static_validate and graders read it."""
    return {"item_id": it["item_id"], "area": it["area"], "repeat": rep, "finish_reason": finish,
            "text": text, "n_prompt_tokens": usage.get("input_tokens"),
            "n_output_tokens": usage.get("output_tokens"), "error": error, "wall_s": round(wall, 2),
            "meta": {"response_id": msg_id, "model_returned": model, "usage": usage},
            "prompt_sha256": sha256_bytes(it["prompt"].encode()), "item_digest": it["item_digest"]}


FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "refusal",
          "model_context_window_exceeded": "length"}


def finish_of(stop_reason) -> str:
    """Unknown stop reasons are provider-side unknowns: "error" (a missing measurement, fable F5),
    never a format failure charged to the model. The raw reason is kept in meta."""
    return FINISH.get(stop_reason, "error")


def execute(a, p: dict) -> int:
    if p["worst_case_usd"] > a.max_usd:
        raise SystemExit(f"worst case ${p['worst_case_usd']} > approved ${a.max_usd}: refusing")
    import anthropic                                   # execute mode only
    client = anthropic.Anthropic(max_retries=0)        # retries are attempts: protocol says 0
    timeout_exc = getattr(anthropic, "APITimeoutError", None)
    arm = ARMS[a.arm]
    items = load_items(Path(a.prompts), Path(a.manifest))
    out = Path(a.out)
    # The in-loop guard uses the largest single-call worst case, not the mean (fable F6).
    per_call_worst = max(worst_case_usd([it], arm, a.max_tokens, 1) for it in items)
    # Refuse a rerun into a used --out before touching anything, so an earlier run's spend.json is
    # never overwritten (verify D7).
    for rep in range(1, a.repeats + 1):
        if (out / f"generations-{a.arm}-r{rep}.jsonl").exists():
            raise FileExistsError(f"{out}/generations-{a.arm}-r{rep}.jsonl exists: refusing to rerun into it")
    spent, calls, stop, rc = 0.0, 0, "completed", 0
    try:
        for rep in range(1, a.repeats + 1):
            with open(out / f"generations-{a.arm}-r{rep}.jsonl", "x") as fh:
                for it in items:
                    if spent + per_call_worst > a.max_usd:
                        print(f"stop: ${spent:.2f} spent, next call could exceed ${a.max_usd}", file=sys.stderr)
                        stop, rc = "budget_stop", 3
                        return rc
                    t0 = time.monotonic()
                    calls += 1
                    try:
                        with client.messages.stream(timeout=WALL_S, **request_kwargs(
                                arm, a.max_tokens, a.effort, it["prompt"])) as stream:
                            msg = stream.get_final_message()
                    except anthropic.APIError as e:          # recorded, never retried
                        finish = "timeout" if timeout_exc is not None and isinstance(e, timeout_exc) else "error"
                        fh.write(json.dumps(record(it, rep, None if finish == "error" else "", finish, {},
                                                   time.monotonic() - t0, None, None,
                                                   error=f"{type(e).__name__}: {e}"[:500])) + "\n")
                        continue
                    usage = msg.usage.model_dump() if hasattr(msg.usage, "model_dump") else dict(msg.usage)
                    spent += (usage.get("input_tokens", 0) * arm["in"] + usage.get("output_tokens", 0) * arm["out"]) / 1e6
                    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                    row = record(it, rep, text, finish_of(msg.stop_reason), usage, time.monotonic() - t0,
                                 msg.id, msg.model)
                    row["meta"]["stop_reason_raw"] = str(msg.stop_reason)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
    except BaseException as e:
        stop, rc = f"exception: {type(e).__name__}", 1
        raise
    finally:
        # Always written, including on a budget stop or a crash (fable F7).
        (out / "spend.json").write_text(json.dumps({"estimated_usd": round(spent, 4), "calls": calls,
                                                    "stop": stop, "approved_by": a.approved_by,
                                                    "max_usd": a.max_usd}, indent=1))
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["plan", "execute"])
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--approved-by", default="")
    ap.add_argument("--max-usd", type=float, default=0.0)
    a = ap.parse_args(argv)
    p = plan(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"plan-{a.arm}.json").write_text(json.dumps(p, indent=1))
    print(json.dumps(p, indent=1))
    if a.mode == "plan":
        return 0
    if not a.approved_by.strip() or a.max_usd <= 0:
        raise SystemExit("execute needs --approved-by and a positive --max-usd (owner spend approval)")
    return execute(a, p)


if __name__ == "__main__":
    sys.exit(main())
