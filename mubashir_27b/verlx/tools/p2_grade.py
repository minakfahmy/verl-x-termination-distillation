"""Executable grading of saved P2 generations with code_exec_v3 (owner: opus).

Runs model-generated code, so it refuses to start unless the Apptainer backend is qualified
(ApptainerBackend.qualification_failure() is None: owner-approved record, matching image,
flags, limit layer and every required check). The gate is checked before any response is
parsed. Meant for a Slurm CPU job (slurm/p2_grade_cpu.sbatch), never a login node or a laptop.

Inputs are read only and their sha256 is recorded. Per response: terminal, flags, case pass
counts, a failure category and the stderr tail. Infrastructure errors (InfraError ->
"infra_error") get at most one retry and are never counted as model failures.

Execution log (added 2026-10-12 after job <job-id>): steps.jsonl has one line per sandbox run (and
one per response that never ran): task id, attempt, run_seq (= "run" in diag.jsonl; the Slurm
step id is <job>.<run_seq - 1> when every run is one srun step, recorded as inferred), exit code,
runtime, failure category and sandbox infrastructure status. The same fields are copied into
the response's results.jsonl row.

Usage (repo root): python3 -I tools/p2_grade.py --gen p2/runs/p2gen-<job-id>/gen --out DIR
       --image SIF --record RECORD.json --seccomp-profile JSON --work-root /dev/shm/verlx-sbx
       --step-prefix "srun --overlap -n1 -c1 --mem=1G --quiet" [--apptainer PATH]
       python3 -I tools/p2_grade.py summarize DIR/results.jsonl      (no execution)

Optional --manifest MANIFEST.json (proposed amendment A9 item 4, opt-in; without it nothing changes): before
the sandbox is touched, every item named in the generations file must appear in the manifest's "items" list and
its fixture's Item.digest() must equal the recorded item_digest; otherwise the run is REFUSED (exit 5) and
nothing is graded. The manifest's sha256 is recorded in summary.json inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shlex
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verlx_harness.backends.apptainer import ApptainerBackend           # noqa: E402
from verlx_harness.execution import ExecutionPolicy, TrustedFixtureSubprocess  # noqa: E402
from verlx_harness.fixtures import load_items                           # noqa: E402
from verlx_harness.graders import code_exec_v3 as v3                    # noqa: E402
from verlx_harness.p3failure import is_resource_kill                    # noqa: E402
from verlx_harness.render import parse_output                           # noqa: E402
from verlx_harness.schema import Candidate                              # noqa: E402

AREAS = ("coding", "swe", "ai_eng", "deep_learning")
GEN_FILE = "generations-r1.jsonl"   # default; --gen-file takes any runner's name (fable F8)
MEMORY_RC = {125, 137, -9}          # srun step OOM (MEASURED 0:125 in sacct) or SIGKILL; subset of p3failure's


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_assets() -> dict:
    out = {}
    for f in sorted((ROOT / "tools" / "v3items").glob("*.py")):
        if f.stem == "__init__":
            continue
        spec = importlib.util.spec_from_file_location(f"v3items_{f.stem}", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        for iid, hidden in m.build().items():
            if iid in out:
                raise SystemExit(f"{iid} defined twice")
            out[iid] = hidden
    return out


class Recording:
    """Wraps the qualified backend and keeps the last ExecResult for failure analysis."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.last = None
        self.runs = 0                   # == the backend's run counter ("run" in diag.jsonl)

    @property
    def isolation_qualified(self):
        return self.inner.isolation_qualified

    def run(self, *a, **k):
        self.last = None
        self.runs += 1
        self.last = self.inner.run(*a, **k)
        return self.last


def category(out, last) -> str:
    t = out.terminal
    if t == "success":
        return "pass"
    if t in ("infra_error", "timeout", "malformed", "truncation", "unauthorized_side_effect"):
        return t
    if t == "failure":
        rc = out.diagnostics.get("returncode")
        err = last.stderr if last else ""
        crashed = bool({"nonzero_exit", "missing_cases", "bad_record"} & set(out.flags))
        # rc set and the legacy "MemoryError" substring rule are P2 behaviour (test_memerr_substring);
        # the shared OOM-text predicate (MEASURED step-OOM shape, F10) only applies to a crashed run
        # (verify D6), and a MemoryError raised inside a case counts too.
        if (rc in MEMORY_RC or "MemoryError" in err or (crashed and is_resource_kill(rc, err))
                or "raised:MemoryError" in out.flags):
            return "memory_limit"
        if "nonzero_exit" in out.flags or "missing_cases" in out.flags or "bad_record" in out.flags:
            return "runtime_error"
        return "wrong_answer"
    return t


def sandbox_status(outcome, executed: bool, recreated: int) -> str:
    """Infrastructure state of one sandbox run, separate from the model's verdict."""
    if not executed:
        return "not_executed"
    if outcome.terminal == "infra_error":
        return "infra_error:" + ",".join(outcome.flags or ("unknown",))
    return "ok_work_root_recreated" if recreated else "ok"


def grade_response(item, g, hidden, rec, pol, steps_fh, be, *, parse, extra=None):
    """Grade one saved response; append one steps.jsonl line per sandbox run (or one not_executed
    line) and return the results.jsonl row. ``parse`` returns (payload, err)."""
    iid = item.id
    item = replace(item, grader="code_exec_v3")
    job = os.environ.get("SLURM_JOB_ID", "")
    text = g.get("text") or ""         # an error row may carry null text (fable F20)
    fin = g.get("finish_reason")
    row = {"item_id": iid, "area": g["area"], "repeat": g["repeat"],
           "finish_reason": fin,
           "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "cases_expected": len(hidden["expect"]["cases"]), **(extra or {})}
    if "arm" in g:
        row["arm"] = g["arm"]
    if not text.strip():
        row["response_empty"] = True      # p3failure reads this: MISSING_RESPONSE unless explained (D5)
    rec.last = None             # a parse-error row must not inherit the previous run's stderr
    if fin == "error":
        # Provider fault: a missing measurement, never parsed as the model's output (fable F9).
        err = ("infra_error", ("backend_error",))
        payload = None
    elif fin == "timeout":
        # Generation wall exceeded (hf_local episode wall, frontier SDK timeout): a counted timeout (F11).
        err = ("timeout", ("generation_timeout",))
        payload = None
    else:
        payload, err = parse(item, text, truncated=fin == "length")
    attempts, steps = [], []
    if err:
        outcome = v3._outcome(err[0], err[1])
        steps.append({"attempt": 0, "executed": False, "run_seq": None, "slurm_step_inferred": None,
                      "exit_code": None, "timed_out": None, "runtime_s": None, "host_s": None,
                      "terminal": outcome.terminal, "sandbox_status": "not_executed"})
    else:
        cand = Candidate(iid, f"{g.get('arm', 'qwen')}-r{g['repeat']}", "model", payload)
        for attempt in (1, 2):          # at most one retry, only after an infra_error
            runs0, rec0 = rec.runs, getattr(be, "work_root_recreations", 0)
            t0 = time.monotonic()
            outcome = v3.grade(item, cand, hidden, pol)
            host_s = round(time.monotonic() - t0, 3)
            attempts.append(outcome.terminal)
            executed = rec.runs > runs0
            last = rec.last if executed else None
            recreated = getattr(be, "work_root_recreations", 0) - rec0
            steps.append({"attempt": attempt, "executed": executed,
                          "run_seq": rec.runs if executed else None,
                          "slurm_step_inferred": f"{job}.{rec.runs - 1}" if executed and job else None,
                          "exit_code": getattr(last, "returncode", None),
                          "timed_out": getattr(last, "timed_out", None),
                          "runtime_s": round(last.wall_s, 3) if isinstance(getattr(last, "wall_s", None), float) else None,
                          "host_s": host_s, "terminal": outcome.terminal,
                          "work_root_recreated": recreated,
                          "sandbox_status": sandbox_status(outcome, executed, recreated)})
            if outcome.terminal != "infra_error":
                break
    d = outcome.diagnostics
    row.update(terminal=outcome.terminal, flags=list(outcome.flags), attempts=attempts,
               cases_passed=d.get("passed", 0), cases_total=d.get("total", 0),
               failed_cases=d.get("failed", []), returncode=d.get("returncode"),
               observed_exc=d.get("observed_exc", {}), wrong_value=d.get("wrong_value", []),
               wall_s=d.get("wall_s"), category=category(outcome, rec.last),
               stderr_tail=(rec.last.stderr[-600:] if rec.last and outcome.terminal != "success" else ""))
    final = steps[-1]
    row.update(exit_code=final["exit_code"], run_seq=final["run_seq"],
               slurm_step_inferred=final["slurm_step_inferred"], sandbox_status=final["sandbox_status"])
    for st in steps:
        st.update(task_id=iid, area=g["area"], repeat=g["repeat"], failure_category=row["category"],
                  **(extra or {}))
        steps_fh.write(json.dumps(st, sort_keys=True) + "\n")
    steps_fh.flush()
    return row


def manifest_digest_problems(manifest: dict, items: dict, item_ids) -> list:
    """A9 item 4: items whose fixture digest differs from the manifest's item_digest (empty = all match)."""
    want = {e["item_id"]: e.get("item_digest") for e in manifest.get("items", [])}
    out = []
    for iid in sorted(set(item_ids)):
        if iid not in want:
            out.append(f"{iid}: not in the manifest")
        elif iid not in items:
            out.append(f"{iid}: no fixture item")
        elif items[iid].digest() != want[iid]:
            out.append(f"{iid}: fixture digest {items[iid].digest()[:12]} != manifest item_digest {str(want[iid])[:12]}")
    return out


def gen_path(gen_dir, gen_file: str = GEN_FILE) -> Path:
    """The generations file to grade: a plain file name inside gen_dir, never a path."""
    if "/" in gen_file or gen_file in ("", ".", ".."):
        raise ValueError(f"--gen-file must be a file name: {gen_file!r}")
    return Path(gen_dir) / gen_file


def wilson(k: int, n: int, z: float = 1.959964) -> list | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def summarize(rows: list) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["area"]].append(r)
    def block(rs):
        # Infra and provider faults are missing measurements, excluded and counted (fable F9).
        scored = [r for r in rs if r["terminal"] != "infra_error" and r.get("finish_reason") != "error"]
        k = sum(r["terminal"] == "success" for r in scored)
        cases_p = sum(r.get("cases_passed", 0) for r in scored)
        cases_t = sum(r.get("cases_total", 0) for r in scored)
        # Strict unit-test rate: items that never reached the checks count as 0 of their cases.
        strict_t = sum(r.get("cases_expected", 0) for r in scored)
        return {"n": len(rs), "scored": len(scored), "infra_excluded": len(rs) - len(scored),
                "task_success": k, "task_success_rate": round(k / len(scored), 4) if scored else None,
                "task_success_wilson95": wilson(k, len(scored)),
                "cases_passed": cases_p, "cases_in_checked_items": cases_t,
                "unit_test_pass_rate_checked": round(cases_p / cases_t, 4) if cases_t else None,
                "unit_test_pass_rate_strict": round(cases_p / strict_t, 4) if strict_t else None,
                "terminals": dict(Counter(r["terminal"] for r in rs)),
                "categories": dict(Counter(r["category"] for r in rs))}
    out = {a: block(by[a]) for a in AREAS if by[a]}
    out["combined"] = block(rows)
    return out


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "summarize":
        rows = [json.loads(ln) for ln in Path(argv[1]).read_text().splitlines()]
        print(json.dumps(summarize(rows), indent=2))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen", required=True)
    ap.add_argument("--gen-file", default=GEN_FILE,
                    help="generations file inside --gen (frontier_run writes generations-<arm>-r<rep>.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--apptainer", default="apptainer")
    ap.add_argument("--image", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--seccomp-profile", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--step-prefix", required=True)
    ap.add_argument("--diag-log", default="")
    ap.add_argument("--manifest", default="",
                    help="opt-in (A9): refuse unless every graded item's digest equals the manifest's item_digest")
    a = ap.parse_args(argv)
    if a.manifest:
        gen0 = gen_path(a.gen, a.gen_file)
        ids = [json.loads(ln)["item_id"] for ln in gen0.read_text().splitlines() if ln.strip()]
        fx = {i.id: i for i, _, _ in load_items(ROOT / "fixtures", "dev")}
        bad = manifest_digest_problems(json.loads(Path(a.manifest).read_text()), fx, ids)
        if bad:
            for b in bad:
                print("REFUSED: item digest check:", b, file=sys.stderr)
            return 5

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    be = ApptainerBackend(a.image, a.record, apptainer=a.apptainer,
                          step_prefix=tuple(shlex.split(a.step_prefix)),
                          seccomp_profile=a.seccomp_profile, work_root=a.work_root,
                          diag_log=a.diag_log or None)
    why = be.qualification_failure()
    gate = {"qualified": why is None, "reason": why, "record": a.record,
            "record_sha256": sha256_file(a.record) if Path(a.record).is_file() else None,
            "limit_layer": be.limit_layer(), "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "gate.json").write_text(json.dumps(gate, indent=2, sort_keys=True))
    if why is not None:
        print("REFUSED: sandbox not qualified:", why, file=sys.stderr)
        return 3

    gen = gen_path(a.gen, a.gen_file)
    inputs = {"generations_sha256": sha256_file(gen)}
    if a.manifest:
        inputs["manifest_sha256"] = sha256_file(a.manifest)
    assets = load_assets()
    items = {i.id: i for i, _, _ in load_items(ROOT / "fixtures", "dev")}
    rec = Recording(be)
    pol = ExecutionPolicy(TrustedFixtureSubprocess(), isolated=rec)
    rows = []
    with open(out / "results.jsonl", "w") as fh, open(out / "steps.jsonl", "w") as sfh:
        for ln in gen.read_text().splitlines():
            g = json.loads(ln)
            iid = g["item_id"]
            row = grade_response(items[iid], g, assets[iid], rec, pol, sfh, be, parse=parse_output)
            rows.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            print(iid, row["terminal"], row["category"], f"{row['cases_passed']}/{row['cases_expected']}", flush=True)
    inputs["generations_sha256_after"] = sha256_file(gen)
    summary = {"inputs": inputs, "gate": gate, "work_root_recreations": be.work_root_recreations,
               "summary": summarize(rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary["summary"]["combined"], indent=2))
    return 0 if inputs["generations_sha256"] == inputs["generations_sha256_after"] else 4


if __name__ == "__main__":
    sys.exit(main())
