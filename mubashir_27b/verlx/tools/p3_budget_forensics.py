#!/usr/bin/env python3
"""ULTRON reasoning-budget forensics over the saved P3 calibration traces (opus, 2026-10-15).

  p3_budget_forensics.py --gen-dir p3cal/runs/ultron/gen --results p3cal/analysis/results-ultron.jsonl \
      [--greedy-dir p3cal/runs/ultron/gen-greedy --greedy-results GREEDY_RESULTS.jsonl] \
      --items p3cal/items.jsonl [--model-cfg CFG.json] --out p3cal/analysis/BUDGET_FORENSICS.json

Read-only over the evidence: it reads generation rows and graded results and writes one new JSON
report. It never executes model output (see verlx_harness/p3forensics.py). Item groups: items
authored "p2-dev" are the reused P2 dev items, all others are the new calibration items.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verlx_harness import p3forensics as pf  # noqa: E402


def load_jsonl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def terminals(path) -> dict:
    return {(r["item_id"], r["repeat"]): r["terminal"] for r in load_jsonl(Path(path))} if path else {}


def gen_rows(d: Path) -> list:
    rows = []
    for f in sorted(d.glob("generations-r*.jsonl")):
        rows += load_jsonl(f)
    return rows


def analyse(gen_dir: Path, results, thinking: bool) -> tuple:
    run = json.loads((gen_dir / "run.json").read_text())
    term = terminals(results)
    recs = [pf.analyse_row(r, term.get((r["item_id"], r["repeat"])), thinking=thinking) for r in gen_rows(gen_dir)]
    return run, recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--greedy-dir")
    ap.add_argument("--greedy-results")
    ap.add_argument("--items", required=True)
    ap.add_argument("--model-cfg", help="ULTRON-Core model config JSON (for the context-limit finding)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    items = load_jsonl(Path(a.items))
    groups = {i["item_id"]: ("reused_p2" if i["author"] == "p2-dev" else "new_p3cal") for i in items}
    run, recs = analyse(Path(a.gen_dir), a.results, thinking=bool(run_thinking(Path(a.gen_dir))))
    greedy_ok, greedy_recs, greedy_run = {}, [], None
    if a.greedy_dir:
        greedy_run, greedy_recs = analyse(Path(a.greedy_dir), a.greedy_results, thinking=False)
        greedy_ok = {r["item_id"]: r["class"] == "SUCCESS" for r in greedy_recs}
        pf.corroborate(greedy_recs)
    pf.corroborate(recs, greedy_ok)
    model_cfg = json.loads(Path(a.model_cfg).read_text()) if a.model_cfg else None

    per_item = {}
    for r in recs:
        e = per_item.setdefault(r["item_id"], {"group": groups.get(r["item_id"]), "classes": [], "think_tokens": []})
        e["classes"].append(r["class"])
        e["think_tokens"].append(r["think_tokens"] if r["think_closed"] else None)
    for i, e in per_item.items():
        e["greedy"] = next((g["class"] for g in greedy_recs if g["item_id"] == i), None)

    report = {
        "schema": "p3-budget-forensics/1",
        "inputs": {"gen_dir": a.gen_dir, "results": a.results, "greedy_dir": a.greedy_dir,
                   "greedy_results": a.greedy_results, "items": a.items, "job": run.get("job"),
                   "generation": run.get("generation")},
        "thresholds": {"loop_window": pf.LOOP_WINDOW, "loop_max_period": pf.LOOP_MAX_PERIOD,
                       "loop_ngram": pf.LOOP_NGRAM, "loop_repeat_fraction": pf.LOOP_REPEAT_FRACTION},
        "vendor": pf.VENDOR,
        "config_audit": pf.config_audit(run, model_cfg),
        "summary": pf.summarise(recs, groups),
        "summary_greedy": pf.summarise(greedy_recs, groups) if greedy_recs else None,
        "per_item": per_item,
        "records": recs,
        "records_greedy": greedy_recs,
    }
    Path(a.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    s = report["summary"]
    print(json.dumps({k: s[k] for k in ("attempts", "by_class", "by_subclass", "finish_reasons",
                                        "success_given_think_closed", "truncated_degenerate_loops",
                                        "truncated_with_draft", "defect_rows")}, indent=1))
    return 0


def run_thinking(gen_dir: Path) -> bool:
    return bool((json.loads((gen_dir / "run.json").read_text()).get("generation") or {}).get("enable_thinking"))


if __name__ == "__main__":
    sys.exit(main())
