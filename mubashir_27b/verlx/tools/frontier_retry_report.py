#!/usr/bin/env python3
"""Provider retry and missingness report for frontier runner schema 2 output (owner: opus, 2026-10-15).

Reporting conditions of prereg amendment A4 (review mission a9ec6278): per arm, per item and per tier,
logical attempts, counted and missing attempts by class, provider invocations, retries, backoff time,
rate-limit refusals (structured, i.e. verified pre-generation, kept apart), losses that may have
reached the model, and the first-invocation sensitivity set: the attempt ids accepted only after a
retry, which the analysis drops to show the result without any retry. Read-only; never scores.

  frontier_retry_report.py --run DIR [--run DIR ...] [--items p3cal/items.jsonl] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_cli_run import RUNNER_SCHEMA, _scan  # noqa: E402


def _blank():
    return {"logical_attempts": 0, "counted": 0, "missing": 0, "missing_by_class": defaultdict(int),
            "invocations": 0, "budgeted_invocations": 0, "retries": 0, "backoff_s": 0.0,
            "rate_limit_refusals": 0, "rate_limit_verified": 0, "uncertain_losses": 0,
            "accepted_after_retry": 0, "wall_s": 0.0}


def report(run_dirs, items_path=None) -> dict:
    tiers = {}
    if items_path:
        for ln in Path(items_path).read_text().splitlines():
            if ln.strip():
                it = json.loads(ln)
                tiers[it["item_id"]] = it.get("tier", "unknown")
    groups = defaultdict(_blank)
    after_retry = []

    def bump(keys, field, v=1):
        for k in keys:
            groups[k][field] += v
    for d in map(Path, run_dirs):
        for jp in sorted(d.glob("invocations-*.jsonl")):
            arm = jp.name[len("invocations-"):-len(".jsonl")]
            ends = [e for e in _scan(jp)[0] if e["event"] == "end"]
            for e in ends:
                keys = [("arm", arm), ("item", arm, e["item_id"]), ("tier", arm, tiers.get(e["item_id"], "unknown"))]
                bump(keys, "invocations")
                bump(keys, "budgeted_invocations", int(e["budgeted"]))
                bump(keys, "retries", int(bool(e.get("retry"))))
                bump(keys, "backoff_s", float(e.get("wait_s") or 0.0))
                if e["class"] == "PROVIDER_RATE_LIMIT":
                    bump(keys, "rate_limit_refusals")
                    bump(keys, "rate_limit_verified", int(bool(e.get("pre_generation_verified"))))
                bump(keys, "uncertain_losses", int(bool(e.get("model_may_have_run"))))
        for gp in sorted(d.glob("generations-*-r*.jsonl")):
            arm = gp.name[len("generations-"):].rsplit("-r", 1)[0]
            if not (d / f"invocations-{arm}.jsonl").exists():
                raise SystemExit(f"{gp}: no invocation journal (runner schema 1 output, or not a run directory)")
            for r in _scan(gp)[0]:
                m = r.get("meta") or {}
                if m.get("runner_schema") != RUNNER_SCHEMA:
                    raise SystemExit(f"{gp}: runner schema 1 rows have no invocation journal")
                keys = [("arm", arm), ("item", arm, r["item_id"]), ("tier", arm, tiers.get(r["item_id"], "unknown"))]
                bump(keys, "logical_attempts")
                bump(keys, "wall_s", float(r.get("wall_s") or 0.0))
                if r["finish_reason"] == "error":
                    bump(keys, "missing")
                    for k in keys:
                        groups[k]["missing_by_class"][m.get("failure_class", "unknown")] += 1
                else:
                    bump(keys, "counted")
                    if (m.get("provider_invocations") or 1) > 1:
                        bump(keys, "accepted_after_retry")
                        after_retry.append(m.get("attempt_id") or f"{arm}:{r['item_id']}:r{r['repeat']}")
    out = {"by_arm": {}, "by_item": {}, "by_tier": {}}
    for k, v in sorted(groups.items()):
        v = {**v, "missing_by_class": dict(v["missing_by_class"]), "backoff_s": round(v["backoff_s"], 3),
             "wall_s": round(v["wall_s"], 2)}
        out[{"arm": "by_arm", "item": "by_item", "tier": "by_tier"}[k[0]]][":".join(k[1:])] = v
    out["first_invocation_sensitivity"] = {"drop_attempt_ids": sorted(after_retry),
                                           "note": "re-run the analysis with these attempts treated as missing"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--items")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = report(a.run, a.items)
    text = json.dumps(rep, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
