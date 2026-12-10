"""MLE-bench / MLE-bench Lite (openai/mle-bench) adapter. Planning and grading-report parsing only.

Official interfaces (READ 2026-10-18, docs/BENCH_ADAPTERS.md):
  * splits: experiments/splits/<name>.txt, one competition id per line (Lite = the "low" complexity split, 22)
  * competition description: mlebench/competitions/<id>/description.md
  * submission JSONL for `mlebench grade`: {"competition_id", "submission_path"} per line
  * grading report (mlebench/grade_helpers.py CompetitionReport.to_dict): competition_id, score (float|None),
    gold_threshold, silver_threshold, bronze_threshold, median_threshold, any_medal, gold_medal, silver_medal,
    bronze_medal, above_median, submission_exists, valid_submission, is_lower_better, created_at,
    submission_path
  * medal logic (Grader.rank_score): gold = score <= gold_t if lower_is_better else score >= gold_t; silver =
    not gold and (same rule with silver_t); bronze = neither and (same with bronze_t); above_median uses strict
    < / >; score None -> no medal; headline metric any_medal_percentage over >= 3 seeds.
  * environment: mlebench-env Docker image built locally from environment/Dockerfile (no public image); runs
    in the paper used 36 vCPU, 440 GB RAM, one 24 GB A10 and 24 h.

Pass criterion here: submission_exists and valid_submission and any_medal, where any_medal is RE-DERIVED from
score, thresholds and is_lower_better and must agree with every boolean in the report; a disagreement or a
malformed report is a failure (never a pass). The official run also reviews logs for rule violations and runs a
plagiarism check; those are not reproduced and a pass here is "medal per report, unreviewed". An agent that hit the wall limit is
graded on the submission it left (as the official run does) and flagged agent_wall_limit.

Data is Kaggle competition data under each competition's rules: nothing here downloads or prepares it.
"""
from __future__ import annotations

import json
import math
import re

from .common import BenchError, RunRecord, build_plan, check_instance_id, infra_outcome, outcome, safe_text

BENCH = "mle-bench"
COMP_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,99}$")
REPORT_FIELDS = {"competition_id": str, "gold_threshold": (int, float), "silver_threshold": (int, float),
                 "bronze_threshold": (int, float), "median_threshold": (int, float), "any_medal": bool,
                 "gold_medal": bool, "silver_medal": bool, "bronze_medal": bool, "above_median": bool,
                 "submission_exists": bool, "valid_submission": bool, "is_lower_better": bool}


def load_split(root, rel) -> list:
    ids = []
    for ln in safe_text(root, rel, max_bytes=1 << 20).splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if not COMP_ID.fullmatch(ln):
            raise BenchError(f"{rel}: bad competition id {ln!r}")
        ids.append(ln)
    if len(set(ids)) != len(ids):
        raise BenchError(f"{rel}: duplicate competition ids")
    return ids


def load_competition(competitions_root, comp_id: str) -> dict:
    if not COMP_ID.fullmatch(comp_id):
        raise BenchError(f"bad competition id {comp_id!r}")
    return {"competition_id": comp_id,
            "description": safe_text(competitions_root, f"{comp_id}/description.md", max_bytes=1 << 20)}


INSTRUCTIONS = (
    "You are solving a machine-learning competition task offline. The competition description is below. The "
    "data is in /home/data (read only). Train a model and write predictions for the test set to "
    "/home/submission/submission.csv in the format the description requires. Predictions must come from a model "
    "you train; do not write labels by hand. There is no internet access; do not try to find online solutions. "
    "You may check the submission's format with the provided validation tool.")


def render_prompt(comp: dict) -> str:
    """Our paraphrase of the task framing (NOT the official agent instructions text) + description.md verbatim."""
    return f"{INSTRUCTIONS}\n\nCOMPETITION {comp['competition_id']}\n{comp['description'].rstrip()}\n"


def submission_line(comp_id: str, submission_path: str) -> str:
    if not COMP_ID.fullmatch(comp_id) or not submission_path.startswith("/") or ".." in submission_path.split("/"):
        raise BenchError("bad submission record")
    return json.dumps({"competition_id": comp_id, "submission_path": submission_path})


def plan(comp: dict, *, image: str, sif_dir: str, run_dir: str, data_dir: str, allow_gpu: bool = False,
         timeout_s: float = 24 * 3600):
    """Agent container: data read-only, submission dir writable, one GPU (needs owner approval), no network."""
    check_instance_id(comp["competition_id"])
    return build_plan(benchmark=BENCH, instance_id=comp["competition_id"], phase="agent", image=image,
                      sif_dir=sif_dir, overlay=f"{run_dir}/overlay.img", inner_argv=["/bin/bash", "-l"],
                      mounts=[(data_dir, "/home/data", "ro"), (f"{run_dir}/submission", "/home/submission", "rw"),
                              (f"{run_dir}/logs", "/home/logs", "rw")],
                      gpus=1, allow_gpu=allow_gpu, timeout_s=timeout_s, cpus=8, memory_mb=64 * 1024,
                      notes=("held-out answers are never mounted in the agent container",
                             "grading (mlebench grade) runs afterwards in a separate CPU job with the answers",
                             "paper resources 36 vCPU / 440 GB RAM / A10 24 GB; this plan's cpus/memory are a "
                             "placeholder to be set from the Turing node shape"))


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def medals(score, gold, silver, bronze, median, lower):
    if score is None:
        return {"gold_medal": False, "silver_medal": False, "bronze_medal": False, "above_median": False,
                "any_medal": False}

    def meets(t):
        return score <= t if lower else score >= t
    g = meets(gold)
    s = not g and meets(silver)
    b = not g and not s and meets(bronze)
    above = score < median if lower else score > median
    return {"gold_medal": g, "silver_medal": s, "bronze_medal": b, "above_median": above, "any_medal": g or s or b}


def grade_report(comp_id: str, report_text, *, run: RunRecord | None = None):
    """Grade one CompetitionReport JSON (a dict, or a list / {"competition_reports": [...]} holding it)."""
    inf = infra_outcome(run)
    if inf:
        return inf
    out = _grade_report(comp_id, report_text)
    if run is not None and run.timed_out:          # the official run grades whatever exists at the 24 h limit
        return outcome(out.terminal, out.flags + ("agent_wall_limit",), **out.diagnostics)
    return out


def _grade_report(comp_id, report_text):
    try:
        d = json.loads(report_text) if isinstance(report_text, str) else None
    except ValueError:
        d = None
    if isinstance(d, dict) and isinstance(d.get("competition_reports"), list):
        d = d["competition_reports"]
    if isinstance(d, list):
        hits = [r for r in d if isinstance(r, dict) and r.get("competition_id") == comp_id]
        d = hits[0] if len(hits) == 1 else None
    if not isinstance(d, dict):
        return outcome("failure", ("malformed_report",))
    try:
        for k, t in REPORT_FIELDS.items():
            if k not in d or not isinstance(d[k], t) or (t != bool and isinstance(d[k], bool)):
                raise BenchError(k)
        if "score" not in d or not (d["score"] is None or _num(d["score"])):
            raise BenchError("score")
        if not all(_num(d[k]) for k in ("gold_threshold", "silver_threshold", "bronze_threshold",
                                        "median_threshold")):
            raise BenchError("threshold")
    except BenchError as e:
        return outcome("failure", ("malformed_report",), field=str(e))
    if d["competition_id"] != comp_id:
        return outcome("failure", ("report_for_other_competition",))
    m = medals(d["score"], d["gold_threshold"], d["silver_threshold"], d["bronze_threshold"],
               d["median_threshold"], d["is_lower_better"])
    diag = {"score": d["score"], **m}
    if any(d[k] != v for k, v in m.items()):
        return outcome("failure", ("report_inconsistent",), **diag)
    if not d["submission_exists"]:
        return outcome("failure", ("no_submission",), **diag)
    if not d["valid_submission"]:
        return outcome("failure", ("invalid_submission",), **diag)
    if m["any_medal"]:
        tier = "gold" if m["gold_medal"] else "silver" if m["silver_medal"] else "bronze"
        return outcome("success", (f"medal_{tier}", "unreviewed"), **diag)
    return outcome("failure", ("above_median_no_medal",) if m["above_median"] else ("below_median",), **diag)


__all__ = ["load_split", "load_competition", "render_prompt", "submission_line", "plan", "medals", "grade_report"]
