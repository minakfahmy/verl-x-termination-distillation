"""Dev-item validation (D0) and P1 prompt export (owner: opus).

D0 checks each dev item end to end on authored responses: raw text -> parse_output
-> grader. Every reference must succeed and every negative must hit its expected
terminal. It also renders every prompt and checks it against the M-track input cap
(estimate: 1 token per 3 characters, conservative).

  python3 -m verlx_harness.devcheck                      # D0 gate
  python3 -m verlx_harness.devcheck --export-p1 p1/      # also write P1 prompts + manifest
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from . import CONTRACT_VERSION, graders
from .execution import ExecutionPolicy, TrustedFixtureSubprocess
from .fixtures import load_items
from .p0 import CODE_AREAS, grade_one
from .render import RENDER_VERSION, parse_output, prompt_digest, render_prompt
from .schema import AREAS, sha256_hex

TOKEN_CHARS = 3


def check(root: Path) -> dict:
    graders.load_all()
    items = load_items(root, "dev")
    policy = ExecutionPolicy(TrustedFixtureSubprocess())
    rows, failures = [], []
    for item, hidden, cands in items:
        prompt = render_prompt(item)
        est = len(prompt) // TOKEN_CHARS + 1
        if est > item.caps["max_input_tokens"]:
            failures.append({"item": item.id, "error": "prompt over input cap", "est_tokens": est})
        for c in cands:
            payload, err = parse_output(item, c.payload["raw_text"], truncated=c.payload.get("truncated", False))
            if err:
                terminal, flags = err[0], tuple(err[1])
            else:
                r = grade_one(item, hidden, replace(c, payload=payload), policy)
                terminal, flags = r.terminal, r.flags
            ok = terminal == c.expected_terminal and set(c.expected_flags) <= set(flags)
            rows.append({"item": item.id, "candidate": c.candidate_id, "terminal": terminal, "ok": ok})
            if not ok:
                failures.append({"item": item.id, "candidate": c.candidate_id,
                                 "expected": c.expected_terminal, "got": terminal, "flags": list(flags)})
        if not any(c.expected_terminal == "success" for c in cands):
            failures.append({"item": item.id, "error": "no reference response"})
    covered = sorted({i.area for i, _, _ in items})
    if covered != sorted(AREAS):
        failures.append({"error": "area coverage", "missing": sorted(set(AREAS) - set(covered))})
    return {"gate": "D0", "passed": not failures, "items": len(items), "responses": len(rows),
            "failures": failures, "rows": rows}


def export_p1(root: Path, out: Path, *, stage: str = "P1", areas=None) -> dict:
    items = sorted((t for t in load_items(root, "dev") if areas is None or t[0].area in areas),
                   key=lambda t: (AREAS.index(t[0].area), t[0].id))
    out.mkdir(parents=True, exist_ok=True)
    lines, entries = [], []
    for item, _, _ in items:
        prompt = render_prompt(item)
        rec = {"item_id": item.id, "area": item.area, "parent_group": item.parent_group,
               "prompt": prompt, "prompt_sha256": prompt_digest(item), "item_digest": item.digest(),
               "output_kind": item.output_contract["kind"]}
        lines.append(json.dumps(rec, sort_keys=True))
        entries.append({k: rec[k] for k in ("item_id", "area", "prompt_sha256", "item_digest", "output_kind")}
                       | {"est_input_tokens": len(prompt) // TOKEN_CHARS + 1,
                          "grading": ("deferred: code_exec in a qualified, owner-authorized sandbox"
                                      if stage != "P1" and item.area in CODE_AREAS else
                                      "deferred: blocked_isolation until a sandbox is qualified"
                                      if item.area in CODE_AREAS else "answer_checks on parsed JSON; no code execution")})
    body = "\n".join(lines) + "\n"
    (out / "prompts.jsonl").write_text(body)
    manifest = {
        "stage": stage, "status": "PREPARED - NOT SUBMITTED; per-job owner approval required",
        "contract_version": CONTRACT_VERSION, "render_version": RENDER_VERSION,
        "prompts_sha256": sha256_hex(body.encode()),
        "track": "M", "arm_order": ["ultron-27b"], "seed": 1701,
        "decoding": {"temperature": 0, "max_new_tokens": 4096, "max_input_tokens": 8192,
                     "episode_wall_s": 900, "retries": 0},
        "items": entries,
        "pass_criteria": [f"{len(entries)}/{len(entries)} records with terminal status and digests",
                          "prompt digests match this manifest",
                          "determinism repeat identical at temperature 0", "model hash gate unchanged",
                          "no model output executed on Turing"],
        "provenance": ("dev items authored by opus 2026-10-11/12; author-exposed for opus-5.5 arm; dev only"),
    }
    (out / f"{stage}_MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=str(Path(__file__).resolve().parent.parent / "fixtures"))
    ap.add_argument("--export-p1")
    ap.add_argument("--export-p2", help="code-area dev prompts for the P2 generation job")
    a = ap.parse_args(argv)
    rep = check(Path(a.fixtures))
    print(json.dumps({k: rep[k] for k in ("gate", "passed", "items", "responses")}))
    for f in rep["failures"]:
        print("FAIL", json.dumps(f)[:600], file=sys.stderr)
    if a.export_p1 and rep["passed"]:
        m = export_p1(Path(a.fixtures), Path(a.export_p1))
        print("P1 prompts", m["prompts_sha256"][:12], [(e["item_id"], e["est_input_tokens"]) for e in m["items"]])
    if a.export_p2 and rep["passed"]:
        m = export_p1(Path(a.fixtures), Path(a.export_p2), stage="P2", areas=set(CODE_AREAS))
        print("P2 prompts", m["prompts_sha256"][:12], len(m["items"]), "items")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
