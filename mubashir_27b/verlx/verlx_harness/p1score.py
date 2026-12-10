"""P1 scoring (CPU, no model, never executes model output).

Reads generations-r*.jsonl written by backends/hf_local.py and grades each record through the
same path D0 uses: parse_output -> grade_one. Model output has provenance "model", so code
areas end in blocked_isolation under the execution policy until a sandbox is qualified;
answer-checked areas (tool_selection, agent_task, reasoning, reliability) are fully scored.

  python3 -m verlx_harness.p1score RUN_DIR [--fixtures fixtures] --out RUN_DIR/scores.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import graders
from .execution import ExecutionPolicy, TrustedFixtureSubprocess
from .fixtures import load_items
from .p0 import grade_one
from .render import parse_output
from .schema import Candidate

ARM = "ultron-27b"
NON_TEXT = {"timeout": ("timeout", ("episode_wall",)), "error": ("infra_error", ("backend_error",))}


def score(run_dir: Path, fixtures: Path) -> dict:
    graders.load_all()
    items = {i.id: (i, h) for i, h, _ in load_items(fixtures, "dev")}
    policy = ExecutionPolicy(TrustedFixtureSubprocess())     # no isolated backend: model code is refused
    rows = []
    for path in sorted(run_dir.glob("generations-r*.jsonl")):
        for line in path.read_text().splitlines():
            g = json.loads(line)
            item, hidden = items[g["item_id"]]
            if g["item_digest"] != item.digest():
                raise ValueError(f"{g['item_id']}: item digest in the run differs from the fixtures")
            if g["finish_reason"] in NON_TEXT:
                terminal, flags = NON_TEXT[g["finish_reason"]]
            else:
                payload, err = parse_output(item, g["text"] or "", truncated=g["finish_reason"] == "length")
                if err:
                    terminal, flags = err[0], tuple(err[1])
                else:
                    cand = Candidate(item_id=item.id, candidate_id=f"{ARM}-r{g['repeat']}", provenance="model",
                                     payload=payload)
                    r = grade_one(item, hidden, cand, policy)
                    terminal, flags = r.terminal, r.flags
            rows.append({"item_id": item.id, "area": item.area, "repeat": g["repeat"], "terminal": terminal,
                         "grader": item.grader, "grader_version": graders.VERSIONS[item.grader],
                         "flags": list(flags), "finish_reason": g["finish_reason"],
                         "n_output_tokens": g["n_output_tokens"]})
    scored = [r for r in rows if r["terminal"] != "blocked_isolation"]
    by_rep = {}
    for r in rows:
        by_rep.setdefault(r["repeat"], []).append(r)
    return {"stage": "P1", "arm": ARM, "label": "MEASURED", "records": len(rows),
            "success": sum(r["terminal"] == "success" for r in scored), "scored": len(scored),
            "deferred_blocked_isolation": len(rows) - len(scored),
            "per_repeat": {k: {"success": sum(x["terminal"] == "success" for x in v),
                               "scored": sum(x["terminal"] != "blocked_isolation" for x in v)}
                           for k, v in sorted(by_rep.items())},
            "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--fixtures", default=str(Path(__file__).resolve().parent.parent / "fixtures"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = score(Path(a.run_dir), Path(a.fixtures))
    text = json.dumps(rep, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(json.dumps({k: rep[k] for k in ("records", "scored", "success", "deferred_blocked_isolation",
                                          "per_repeat")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
