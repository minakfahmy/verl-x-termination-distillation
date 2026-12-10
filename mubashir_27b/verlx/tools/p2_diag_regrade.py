"""DIAGNOSTIC re-grade of saved P2 generations (owner: opus, 2026-10-12). NOT an official score.

Answers three questions about P2 job <job-id> without generating anything:
  lenient   Would the malformed responses (official terminal "malformed") pass if their code were
            accepted? Parsed with verlx_harness.render_lenient; fenced code is graded twice
            (last fence = primary, first fence = sensitivity).
  coverage  How do the named items (default dev-dl-006) grade with the current v3 assets?
  replay    (--replay-all) Strict re-grade of every response with the current code and assets, to
            check the official result reproduces and to exercise the execution log on every item.

Same gate as tools/p2_grade.py: refuses (exit 3) before reading any generation unless the
Apptainer backend is qualified. Model code runs only inside that sandbox. The official run
directory is read only; its file hashes are recorded before and after and must not change (exit 4).
Every output row carries "official": false and a variant name.

Usage (repo root, inside a Slurm CPU job): python3 -I tools/p2_diag_regrade.py
       --gen p2/runs/p2gen-<job-id>/gen --official p2/runs/p2grade-<job-id> --out DIR
       --image SIF --record RECORD.json --seccomp-profile JSON --work-root /dev/shm/verlx-sbx
       --step-prefix "srun --overlap -n1 -c1 --mem=1G --quiet" [--coverage-items dev-dl-006]
       [--replay-all] [--apptainer PATH] [--diag-log FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("p2_grade", ROOT / "tools" / "p2_grade.py")
pg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pg)
from verlx_harness.execution import ExecutionPolicy, TrustedFixtureSubprocess  # noqa: E402
from verlx_harness.fixtures import load_items                                 # noqa: E402
from verlx_harness.render import parse_output                                 # noqa: E402
from verlx_harness.render_lenient import LENIENT_VERSION, parse_output_lenient  # noqa: E402

ApptainerBackend = pg.ApptainerBackend


def hash_dir(d: Path) -> dict:
    return {p.name: pg.sha256_file(p) for p in sorted(d.iterdir()) if p.is_file()}


def assets_digest() -> dict:
    return {f.name: pg.sha256_file(f) for f in sorted((ROOT / "tools" / "v3items").glob("*.py"))}


def lenient_parser(fence, rules):
    def parse(item, text, *, truncated=False):
        payload, err, rule = parse_output_lenient(item, text, truncated=truncated, fence=fence)
        rules.append(rule)
        return payload, err
    return parse


def plan(gen_rows, official, coverage_items, replay_all):
    """[(variant, generation row, parse kind)] in a fixed order."""
    malformed = sorted(i for i, r in official.items() if r["terminal"] == "malformed")
    by_id = {g["item_id"]: g for g in gen_rows}
    out = []
    for iid in malformed:
        out.append(("lenient-last", by_id[iid], "lenient-last"))
        out.append(("lenient-first", by_id[iid], "lenient-first"))
    for iid in coverage_items:
        out.append(("coverage", by_id[iid], "strict"))
    if replay_all:
        out += [("replay", g, "strict") for g in gen_rows]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen", required=True)
    ap.add_argument("--official", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--apptainer", default="apptainer")
    ap.add_argument("--image", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--seccomp-profile", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--step-prefix", required=True)
    ap.add_argument("--diag-log", default="")
    ap.add_argument("--coverage-items", default="dev-dl-006")
    ap.add_argument("--replay-all", action="store_true")
    a = ap.parse_args(argv)

    official_dir, out = Path(a.official).resolve(), Path(a.out).resolve()
    if out == official_dir or official_dir in out.parents:
        print("REFUSED: --out must be outside the official run directory", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    be = ApptainerBackend(a.image, a.record, apptainer=a.apptainer,
                          step_prefix=tuple(shlex.split(a.step_prefix)),
                          seccomp_profile=a.seccomp_profile, work_root=a.work_root,
                          diag_log=a.diag_log or None)
    why = be.qualification_failure()
    gate = {"qualified": why is None, "reason": why, "record": a.record,
            "record_sha256": pg.sha256_file(a.record) if Path(a.record).is_file() else None,
            "limit_layer": be.limit_layer(), "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "gate.json").write_text(json.dumps(gate, indent=2, sort_keys=True))
    if why is not None:
        print("REFUSED: sandbox not qualified:", why, file=sys.stderr)
        return 3

    official_hashes = hash_dir(official_dir)
    official = {r["item_id"]: r for r in map(json.loads, (official_dir / "results.jsonl").read_text().splitlines())}
    gen = Path(a.gen) / pg.GEN_FILE
    inputs = {"generations_sha256": pg.sha256_file(gen), "official_dir": str(official_dir),
              "official_files_sha256": official_hashes, "v3items_sha256": assets_digest(),
              "lenient_version": LENIENT_VERSION}
    gen_rows = [json.loads(ln) for ln in gen.read_text().splitlines()]
    coverage = [x for x in a.coverage_items.split(",") if x]
    assets = pg.load_assets()
    items = {i.id: i for i, _, _ in load_items(ROOT / "fixtures", "dev")}
    rec = pg.Recording(be)
    pol = ExecutionPolicy(TrustedFixtureSubprocess(), isolated=rec)
    rows = []
    with open(out / "diag-results.jsonl", "w") as fh, open(out / "steps.jsonl", "w") as sfh:
        for variant, g, kind in plan(gen_rows, official, coverage, a.replay_all):
            iid = g["item_id"]
            rules = []
            parse = (lenient_parser(kind.split("-")[1], rules) if kind.startswith("lenient") else parse_output)
            # The first-fence variant only differs when the lenient rule was fenced_code; it still runs
            # (cheap, and it keeps the plan independent of parsing results).
            off = official[iid]
            extra = {"official": False, "variant": variant,
                     "official_terminal": off["terminal"], "official_cases_passed": off["cases_passed"],
                     "official_cases_expected": off["cases_expected"]}
            row = pg.grade_response(items[iid], g, assets[iid], rec, pol, sfh, be, parse=parse, extra=extra)
            row["parse_rule"] = rules[0] if rules else "strict"
            rows.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            print(variant, iid, row["parse_rule"], row["terminal"], row["category"],
                  f"{row['cases_passed']}/{row['cases_expected']}", flush=True)
    inputs["generations_sha256_after"] = pg.sha256_file(gen)
    inputs["official_files_sha256_after"] = hash_dir(official_dir)
    unchanged = (inputs["generations_sha256"] == inputs["generations_sha256_after"]
                 and official_hashes == inputs["official_files_sha256_after"])
    replay = [r for r in rows if r["variant"] == "replay"]
    summary = {"official": False, "inputs": inputs, "gate": gate, "inputs_unchanged": unchanged,
               "work_root_recreations": be.work_root_recreations,
               "variants": {v: [{k: r[k] for k in ("item_id", "parse_rule", "terminal", "category",
                                                   "cases_passed", "cases_expected", "failed_cases")}
                                for r in rows if r["variant"] == v]
                            for v in ("lenient-last", "lenient-first", "coverage")},
               "replay_summary": pg.summarize(replay) if replay else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps({"inputs_unchanged": unchanged, "variants": summary["variants"]}, indent=1))
    return 0 if unchanged else 4


if __name__ == "__main__":
    sys.exit(main())
