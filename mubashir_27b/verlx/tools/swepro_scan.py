#!/usr/bin/env python3
"""Static eligibility scan for SWE-bench Pro v2 instances (docs/SWEPRO_QUALIFICATION.md §6). Pure text: reads
local copies of the scan fields and verifier scripts, executes nothing, and writes one JSON line per instance.

  --rows    JSONL of {instance_id, repo, repo_language, docker_image, before_repo_set_cmd_last, row_idx}
  --tasks   dir with <instance_id>/tests/{run_script.sh,test.sh}
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verlx_harness.bench import swebench_pro as pro  # noqa: E402
from verlx_harness.bench.common import BenchError, check_instance_id, safe_text  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    recs, test_sh_hashes = [], collections.Counter()
    for line in Path(a.rows).read_text().splitlines():
        r = json.loads(line)
        iid = check_instance_id(r["instance_id"])
        try:
            rs = safe_text(a.tasks, f"{iid}/tests/run_script.sh", max_bytes=1 << 20)
            ts = safe_text(a.tasks, f"{iid}/tests/test.sh", max_bytes=1 << 20)
        except BenchError as e:
            recs.append({**r, "eligible": False, "hits": [["missing_verifier", str(e)[:80], "", 0]]})
            continue
        test_sh_hashes[hashlib.sha256(ts.encode()).hexdigest()] += 1
        hits = pro.static_scan({"run_script.sh": rs, "test.sh": ts,
                                "before_repo_set_cmd[-1]": r["before_repo_set_cmd_last"]})
        recs.append({**r, "eligible": not hits, "hits": [list(h) for h in hits],
                     "run_script_sha256": hashlib.sha256(rs.encode()).hexdigest()})
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    by_repo = collections.defaultdict(lambda: [0, 0])
    by_reason = collections.Counter()
    for r in recs:
        by_repo[r["repo"]][0] += 1
        by_repo[r["repo"]][1] += r["eligible"]
        for reason in {h[0] for h in r["hits"]}:
            by_reason[reason] += 1
    n, e = len(recs), sum(r["eligible"] for r in recs)
    print(json.dumps({"n": n, "eligible": e, "excluded": n - e, "excluded_share": round((n - e) / n, 4) if n else None,
                      "by_repo": {k: {"n": v[0], "eligible": v[1]} for k, v in sorted(by_repo.items())},
                      "instances_by_reason": dict(by_reason), "distinct_test_sh": len(test_sh_hashes)}, indent=1))


if __name__ == "__main__":
    main()
