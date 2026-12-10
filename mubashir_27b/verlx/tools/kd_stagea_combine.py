#!/usr/bin/env python3
"""Stage A (p59) data plumbing for ONE strict screen over rows from several rollout waves (SG-1 on train shard 0,
the shard-1 rollouts and their sentinel top-up). CPU only; reads ids, digests and metadata; never prints row, statement,
test or solution text. Every subcommand is fail-closed, writes into a NEW (absent or empty) directory and records
the sha256 of every input in a manifest beside its outputs.

    kd_stagea_combine.py screen-inputs --candidates C.jsonl [--candidates ...] --problems P.jsonl [--problems ...]
                                       --out DIR
        candidates.jsonl = the candidate files in the given order (byte concatenation, one JSON row per line),
        problems.jsonl = the problems (hidden + public tests) files likewise. Refuses: an example id twice, a
        problem in two problems files (or twice in one), a candidate whose problem has no problems row, an empty
        input. The combined problems file is the hidden material `kd_pilot.py screen-pool --problems` screens
        against, so the screen's hidden-material digest covers every wave's problems at once (calpilot binds ONE
        clearance_hidden_sha256).

    kd_stagea_combine.py families --families F.json [--families ...] --train-ids T.txt [--train-ids ...] --out DIR
        families.json = the union of the family maps (a problem mapped to two different families refuses);
        train_ids.txt = the sorted union of the training-side id lists; each train id must have a family. The
        output feeds `python -m verlx_harness.kd.isolation attest` unchanged (which re-checks every id against
        the held-out manifest and families: nothing is relaxed here).

    kd_stagea_combine.py seqs-subset --seqs seqs-pass1.jsonl --reuse-store STORE --out seqs-score.jsonl
                                     [--expect-reuse N]
        Splits a `kd_pilot.py seqs` file into the rows an existing score store already holds for EXACTLY these
        bytes (ledger id, ids sha256 and position count = len(ids) - score_from, score file present with its
        ledgered hash) and the rows that still need teacher scoring (written verbatim, input line order). A row
        whose id the store holds for other bytes refuses: two stores holding one id is an ambiguous signal source
        (signals._scan), so it must be resolved, never guessed. Writes <out>.subset.json (ids, token totals).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

KIND = "kd-stagea-combine-v1"


class CombineError(RuntimeError):
    pass


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p) -> str:
    return sha_bytes(Path(p).read_bytes())


def _lines(p) -> list:
    """The non-empty lines of a JSONL file, each parsed (a malformed line refuses); the file must end in a newline."""
    raw = Path(p).read_bytes()
    if not raw.strip():
        raise CombineError(f"{p}: empty input")
    if not raw.endswith(b"\n"):
        raise CombineError(f"{p}: last line has no newline (truncated file?)")
    out = []
    for n, line in enumerate(raw.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            out.append((line, json.loads(line)))
        except ValueError:
            raise CombineError(f"{p}: line {n} is not JSON") from None
    return out


def _new_dir(d) -> Path:
    d = Path(d)
    if d.exists() and any(d.iterdir()):
        raise CombineError(f"{d} is not empty (outputs are write-once)")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _seal(m: dict) -> dict:
    body = json.dumps({k: v for k, v in m.items() if k != "self_digest"}, sort_keys=True, separators=(",", ":"))
    return dict(m, self_digest=sha_bytes(body.encode()))


def _problem_id(r: dict) -> str:
    pid = r.get("question_id") or r.get("problem_id")
    if not isinstance(pid, str) or not pid:
        raise CombineError("a problems row without question_id / problem_id")
    return pid


def screen_inputs(candidates, problems, out) -> dict:
    if not candidates or not problems:
        raise CombineError("need at least one --candidates and one --problems file")
    cand_rows, prob_rows = [], []
    eids, pids, inputs = {}, {}, {"candidates": [], "problems": []}
    for f in problems:
        rows = _lines(f)
        for _, r in rows:
            pid = _problem_id(r)
            if pid in pids:
                raise CombineError(f"problem {pid} is in {pids[pid]} and {f} (or twice in one file)")
            pids[pid] = str(f)
        prob_rows += [line for line, _ in rows]
        inputs["problems"].append({"path": str(f), "sha256": sha_file(f), "rows": len(rows)})
    for f in candidates:
        rows = _lines(f)
        for _, r in rows:
            eid, pid = r.get("example_id"), r.get("problem_id")
            if not isinstance(eid, str) or not isinstance(pid, str):
                raise CombineError(f"{f}: a candidate row without example_id / problem_id")
            if eid in eids:
                raise CombineError(f"example id {eid} is in {eids[eid]} and {f} (or twice in one file)")
            eids[eid] = str(f)
            if pid not in pids:
                raise CombineError(f"{eid}: its problem {pid} has no row in any --problems file (no hidden material)")
        cand_rows += [line for line, _ in rows]
        inputs["candidates"].append({"path": str(f), "sha256": sha_file(f), "rows": len(rows),
                                     "problems": len({r["problem_id"] for _, r in rows})})
    d = _new_dir(out)
    (d / "candidates.jsonl").write_text("".join(x + "\n" for x in cand_rows))
    (d / "problems.jsonl").write_text("".join(x + "\n" for x in prob_rows))
    m = _seal({"kind": KIND, "step": "screen-inputs", "inputs": inputs,
               "outputs": {"candidates.jsonl": sha_file(d / "candidates.jsonl"),
                           "problems.jsonl": sha_file(d / "problems.jsonl")},
               "counts": {"candidates": len(cand_rows), "candidate_problems": len({r for r in
                                                                                    (json.loads(x)["problem_id"]
                                                                                     for x in cand_rows)}),
                          "problems": len(prob_rows)},
               "rule": "byte concatenation in argument order; ids unique; every candidate's problem has hidden "
                       "material rows; screened afterwards by kd_pilot.py screen-pool (strict keep), unchanged"})
    (d / "COMBINE_SCREEN_INPUTS.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    return m


def families(fam_files, id_files, out) -> dict:
    if not fam_files or not id_files:
        raise CombineError("need at least one --families and one --train-ids file")
    fam, src, inputs = {}, {}, {"families": [], "train_ids": []}
    for f in fam_files:
        d = json.loads(Path(f).read_text())
        if not isinstance(d, dict) or not d or not all(isinstance(k, str) and isinstance(v, str) and v
                                                       for k, v in d.items()):
            raise CombineError(f"{f}: not a non-empty {{problem_id: family}} map")
        for k, v in d.items():
            if fam.setdefault(k, v) != v:
                raise CombineError(f"{k}: family {fam[k]!r} in {src[k]} but {v!r} in {f}")
            src.setdefault(k, str(f))
        inputs["families"].append({"path": str(f), "sha256": sha_file(f), "entries": len(d)})
    ids = set()
    for f in id_files:
        got = [x.strip() for x in Path(f).read_text().splitlines() if x.strip()]
        if not got:
            raise CombineError(f"{f}: no training id")
        ids |= set(got)
        inputs["train_ids"].append({"path": str(f), "sha256": sha_file(f), "ids": len(got)})
    missing = sorted(i for i in ids if i not in fam)
    if missing:
        raise CombineError(f"{len(missing)} training id(s) without a family, e.g. {missing[:3]}")
    d = _new_dir(out)
    (d / "families.json").write_text(json.dumps(dict(sorted(fam.items())), indent=1, sort_keys=True))
    (d / "train_ids.txt").write_text("".join(i + "\n" for i in sorted(ids)))
    m = _seal({"kind": KIND, "step": "families", "inputs": inputs,
               "outputs": {"families.json": sha_file(d / "families.json"), "train_ids.txt": sha_file(d / "train_ids.txt")},
               "counts": {"families_entries": len(fam), "train_ids": len(ids)},
               "rule": "union of family maps (conflict refuses) and of training ids (each needs a family); the held-out "
                       "check is isolation.attest's, unchanged"})
    (d / "COMBINE_FAMILIES.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    return m


def seqs_subset(seqs, store_dir, out, expect_reuse=None) -> dict:
    from verlx_harness.kd.scorestore import ScoreStore, ids_sha256
    rows = _lines(seqs)
    st = ScoreStore.open_existing(store_dir)
    reuse, todo, seen = [], [], set()
    for line, r in rows:
        sid, ids, a = r.get("id"), r.get("ids"), r.get("score_from")
        if not isinstance(sid, str) or not isinstance(ids, list) or not isinstance(a, int) or not 1 <= a < len(ids):
            raise CombineError(f"{seqs}: a row without a valid id / ids / score_from")
        if sid in seen:
            raise CombineError(f"{sid} appears twice in {seqs}")
        seen.add(sid)
        e = st.done.get(sid)
        if e is None:
            todo.append((line, r))
            continue
        same = (e.get("input_sha256") == ids_sha256(ids) and int(e.get("positions", -1)) == len(ids) - a
                and st.is_done(r))
        if not same:
            raise CombineError(f"{sid}: the store holds this id for other bytes (ids, score_from or score file differ); "
                               "rescoring it would put one id in two stores (ambiguous signal source)")
        reuse.append(r)
    if expect_reuse is not None and len(reuse) != expect_reuse:
        raise CombineError(f"{len(reuse)} rows reusable from {store_dir}, expected exactly {expect_reuse}")
    if not todo:
        raise CombineError("no row needs scoring")
    o = Path(out)
    if o.exists():
        raise CombineError(f"{o} exists (outputs are write-once)")
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text("".join(line + "\n" for line, _ in todo))

    def tok(rs):
        return {"rows": len(rs), "n_tokens": sum(len(r["ids"]) for r in rs),
                "scored_positions": sum(len(r["ids"]) - r["score_from"] for r in rs),
                "by_role": {k: sum(r.get("role") == k for r in rs) for k in sorted({str(r.get("role")) for r in rs})}}
    m = _seal({"kind": KIND, "step": "seqs-subset", "seqs": {"path": str(seqs), "sha256": sha_file(seqs), "rows": len(rows)},
               "reuse_store": {"path": str(store_dir), "manifest_sha256": sha_file(Path(store_dir) / "manifest.json"),
                               "ledger_sha256": sha_file(Path(store_dir) / "done.jsonl")},
               "out": {"path": str(o), "sha256": sha_file(o)},
               "reused": dict(tok(reuse), ids=sorted(r["id"] for r in reuse)),
               "to_score": dict(tok([r for _, r in todo]), ids=[r["id"] for _, r in todo]),
               "rule": "reuse only exact bytes (ledger id + ids sha256 + positions + score-file hash); anything else "
                       "with a stored id refuses; rows to score are the input lines verbatim, input order"})
    Path(str(o) + ".subset.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen-inputs")
    s.add_argument("--candidates", action="append", default=[])
    s.add_argument("--problems", action="append", default=[])
    s.add_argument("--out", required=True)
    s = sub.add_parser("families")
    s.add_argument("--families", action="append", default=[])
    s.add_argument("--train-ids", action="append", default=[])
    s.add_argument("--out", required=True)
    s = sub.add_parser("seqs-subset")
    s.add_argument("--seqs", required=True)
    s.add_argument("--reuse-store", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--expect-reuse", type=int)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "screen-inputs":
            m = screen_inputs(a.candidates, a.problems, a.out)
            print(json.dumps({"counts": m["counts"], "outputs": m["outputs"], "self_digest": m["self_digest"]}))
        elif a.cmd == "families":
            m = families(a.families, a.train_ids, a.out)
            print(json.dumps({"counts": m["counts"], "outputs": m["outputs"], "self_digest": m["self_digest"]}))
        else:
            m = seqs_subset(a.seqs, a.reuse_store, a.out, a.expect_reuse)
            print(json.dumps({k: {x: v for x, v in m[k].items() if x != "ids"} for k in ("reused", "to_score")}
                             | {"out_sha256": m["out"]["sha256"], "self_digest": m["self_digest"]}))
    except CombineError as e:
        print(f"refusing: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
