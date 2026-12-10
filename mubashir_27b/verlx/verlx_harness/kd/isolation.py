"""Held-out isolation enforced in code (review e146fad2 H2).

`attest` checks a set of training-side problem ids against the sealed held-out manifest (ids + content hashes only;
no statement is read) and a complete contest-family map, and writes a read-only, self-digested attestation.
`require` is called by every real entry point that can let a problem influence the student: rollout prompts
(tools/kd_pool.py prompts, tools/kd_drive.py rollout), teacher scoring (tools/kd_teacher.py score) and training
(tools/kd_train.py train). A problem that is not in the attestation, an attestation for another held-out manifest,
or an edited attestation is refused. Before this, `check_train_eval_disjoint` ran only in tests and silently skipped
problems without a family.

    python3 -m verlx_harness.kd.isolation attest --train-ids ids.txt --heldout MANIFEST.json \\
        --heldout-sha256 <published digest> --families families.json --out isolation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

from . import dataset as D

KIND = "kd-isolation-attestation-v1"


class IsolationError(RuntimeError):
    pass


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def attest(train_ids, heldout_path, heldout_sha256: str, families: dict, out_path) -> dict:
    """Refuses unless every held-out and every training id has a family, no training id is held out, and no
    training id shares a family with a held-out item."""
    try:
        body = D.verify_eval_manifest(heldout_path, expected_sha256=heldout_sha256)
    except D.DataError as e:
        raise IsolationError(f"held-out manifest: {e}") from None
    train_ids = sorted(set(train_ids))
    held = sorted(e["item_id"] for e in body["items"])
    missing = [i for i in held + train_ids if i not in families]
    if missing:
        raise IsolationError(f"{len(missing)} id(s) have no family (complete coverage required), e.g. {missing[:5]}")
    try:
        D.check_train_eval_disjoint([{"item_id": i} for i in train_ids], body, families)
    except D.DataError as e:
        raise IsolationError(str(e)) from None
    att = {"kind": KIND, "heldout_manifest_sha256": heldout_sha256, "n_heldout": len(held),
           "heldout_families": len({families[i] for i in held}),
           "families_sha256": _digest(families), "train_ids": train_ids, "train_ids_sha256": _digest(train_ids)}
    att["self_digest"] = _digest(att)
    out = Path(out_path)
    out.write_text(json.dumps(att, sort_keys=True, indent=1))
    os.chmod(out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return att


def load(path, heldout_sha256: str) -> dict:
    att = json.loads(Path(path).read_text())
    body = {k: v for k, v in att.items() if k != "self_digest"}
    if att.get("kind") != KIND or att.get("self_digest") != _digest(body):
        raise IsolationError(f"{path}: not an intact isolation attestation")
    if att["train_ids_sha256"] != _digest(att["train_ids"]):
        raise IsolationError(f"{path}: train id list altered")
    if att["heldout_manifest_sha256"] != heldout_sha256:
        raise IsolationError(f"{path}: attests a different held-out manifest than the published digest")
    return att


def require(path, heldout_sha256: str | None, ids, what: str = "input") -> dict:
    """Every id must be cleared by an intact attestation for the published held-out digest."""
    if not path or not heldout_sha256:
        raise IsolationError(f"{what}: real runs need --isolation and --heldout-sha256 (held-out isolation, H2)")
    att = load(path, heldout_sha256)
    ok = set(att["train_ids"])
    bad = sorted({i for i in ids if i not in ok})
    if bad:
        raise IsolationError(f"{what}: {len(bad)} problem(s) not cleared against the held-out set, e.g. {bad[:5]}")
    return att


# ---- development-evaluation isolation (Phase 5.8, readiness defect D3) ---------------------------------------------
# `kd_drive.py eval --development` previously checked nothing: a development eval of a C1 adapter could silently use
# its own training problems or sealed held-out items. check_dev_items refuses, before any model load, every item that
# overlaps the TRAINING side (ids from clearance entries / attestations / selected or pool rows / id lists, statement
# and content hashes when the training file carries them) or the HELD-OUT side (ids and content hashes of an intact,
# read-only held-out manifest verified against a published digest; contest families when a family map is given).
# Limitation: a held-out manifest carries ids and content digests only (no statement is ever read here), and every
# such digest includes the item id, so a held-out problem re-labelled under a NEW id is caught only through its
# contest family: pass --families (the launcher requires it).
# The custodian's sealed digest is used when given; otherwise the provisional exclusion superset (all held-out
# candidates, a superset of the draw), which is explicitly labelled PROVISIONAL in every record.
PROVISIONAL_SUPERSET_SHA256 = "REDACTED-IN-PORTFOLIO-EXPORT"   # held-out superset digest withheld (see PROVENANCE.md)
DEV_KIND = "kd-dev-eval-isolation-v1"


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def statement_sha256(statement: str) -> str:
    return _sha(statement)


def heldout_content_sha256(item_id: str, canon_key, statement: str) -> str:
    """The held-out manifests' content digest (= kd/screening.content_sha256; kd-tools item_hash)."""
    return D.sha256_bytes(D.canon({"item_id": item_id, "canon_key": canon_key,
                                   "statement_sha256": statement_sha256(statement)}))


def item_hashes(it: dict) -> dict:
    """Every digest an evaluation item can be matched under: its public-item content digest (eval manifests,
    drivers.eval_prompts), its statement digest and the held-out manifests' (item_id, canon_key, statement) digest."""
    st = it.get("statement")
    out = {"content": {D.sha256_bytes(D.canon(it))}, "statement": set()}
    if isinstance(st, str):
        out["statement"].add(statement_sha256(st))
        h = heldout_content_sha256(it["item_id"], it.get("canon_key"), st)
        # the exclusion-superset manifests are written from {item_id, content_sha256} rows (kd_traces.py,
        # kd_data_manifest.py, kd_h4.py), so their entry digest is that row's canonical digest
        out["content"] |= {h, D.sha256_bytes(D.canon({"item_id": it["item_id"], "content_sha256": h}))}
    return out


def _row_id(r: dict):
    return r.get("problem_id") or r.get("item_id") or r.get("question_id")


def training_exclusion(paths) -> dict:
    """The training side of a development evaluation, from one or more files:
      *.json  a leakage clearance ("cleared": ["<problem_id>:<ids sha>"]) or an isolation attestation (train_ids;
              self digest checked);
      *.jsonl rows with problem_id / item_id (selected.jsonl, pool / candidates, public trace inputs); a row's
              "statement", "statement_sha256" and "content_sha256" are excluded too;
      other   one problem id per line (train_ids.txt).
    A file that yields no id is refused (an empty exclusion would clear everything)."""
    if not paths:
        raise IsolationError("development evaluation needs the training side (--dev-exclude: clearance, attestation, "
                             "selected / pool rows or an id list)")
    ids, stmts, contents, files = set(), set(), set(), []
    for p in paths:
        p = Path(p)
        raw = p.read_bytes()
        got = set()
        if p.suffix == ".json":
            d = json.loads(raw)
            if d.get("kind") == KIND:
                body = {k: v for k, v in d.items() if k != "self_digest"}
                if d.get("self_digest") != _digest(body) or d.get("train_ids_sha256") != _digest(d.get("train_ids")):
                    raise IsolationError(f"{p}: not an intact isolation attestation")
                got.update(d["train_ids"])
            elif isinstance(d.get("cleared"), list):
                got.update(e.rsplit(":", 1)[0] for e in d["cleared"])
            else:
                raise IsolationError(f"{p}: neither a clearance nor an isolation attestation")
        elif p.suffix == ".jsonl":
            for line in raw.decode().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if _row_id(r) is None:
                    raise IsolationError(f"{p}: a row without problem_id / item_id")
                got.add(_row_id(r))
                if isinstance(r.get("statement"), str):
                    stmts.add(statement_sha256(r["statement"]))
                    contents.add(heldout_content_sha256(_row_id(r), r.get("canon_key"), r["statement"]))
                for k, dst in (("statement_sha256", stmts), ("content_sha256", contents)):
                    if isinstance(r.get(k), str):
                        dst.add(r[k])
        else:
            got.update(l.strip() for l in raw.decode().splitlines() if l.strip())
        if not got:
            raise IsolationError(f"{p}: no training id found")
        ids |= got
        files.append({"path": str(p), "sha256": hashlib.sha256(raw).hexdigest()})
    return {"ids": ids, "statement_sha256": stmts, "content_sha256": contents, "files": files}


def heldout_status(heldout_sha256: str | None) -> tuple[str, str]:
    """(digest, status): the sealed digest when given, else the provisional superset, labelled as such."""
    if not heldout_sha256 or heldout_sha256 == PROVISIONAL_SUPERSET_SHA256:
        return PROVISIONAL_SUPERSET_SHA256, "provisional"
    return heldout_sha256, "sealed"


def check_dev_items(items, *, training: dict, heldout_path, heldout_sha256: str | None = None,
                    families: dict | None = None) -> dict:
    """Refuses (IsolationError) any development item that is a training problem or a held-out item, by id, by
    statement digest or by content digest, or (with `families`) shares a contest family with either side. Returns
    the record kd_drive binds into the run identity."""
    if not heldout_path:
        raise IsolationError("development evaluation needs --heldout-manifest (the sealed manifest, or the provisional "
                             "EXCLUSION_SUPERSET_MANIFEST.json)")
    digest, status = heldout_status(heldout_sha256)
    try:
        body = D.verify_eval_manifest(heldout_path, expected_sha256=digest)
    except D.DataError as e:
        raise IsolationError(f"held-out manifest ({status}): {e}") from None
    held_ids = {e["item_id"] for e in body["items"]}
    held_content = {e["content_sha256"] for e in body["items"]}
    if len({it["item_id"] for it in items}) != len(items):
        raise IsolationError("duplicate development item ids")
    hits = []
    for it in items:
        iid, h = it["item_id"], item_hashes(it)
        if iid in training["ids"]:
            hits.append(f"{iid}: a training problem (id)")
        if h["statement"] & training["statement_sha256"]:
            hits.append(f"{iid}: a training problem (statement)")
        if h["content"] & training["content_sha256"]:
            hits.append(f"{iid}: a training problem (content)")
        if iid in held_ids:
            hits.append(f"{iid}: a held-out item (id, {status})")
        if h["content"] & held_content:
            hits.append(f"{iid}: a held-out item (content, {status})")
    fam_rec = None
    if families is not None:
        dev_ids = [it["item_id"] for it in items]
        missing = [i for i in dev_ids + sorted(held_ids) if i not in families]
        if missing:
            raise IsolationError(f"{len(missing)} id(s) have no family (complete coverage required), e.g. {missing[:5]}")
        held_f = {families[i] for i in held_ids}
        train_f = {families[i] for i in training["ids"] if i in families}
        for i in dev_ids:
            if families[i] in held_f:
                hits.append(f"{i}: shares family {families[i]} with a held-out item ({status})")
            if families[i] in train_f:
                hits.append(f"{i}: shares family {families[i]} with a training problem")
        fam_rec = {"families_sha256": _digest(families), "training_ids_without_family":
                   len([i for i in training["ids"] if i not in families])}
    if hits:
        raise IsolationError(f"{len(hits)} development item overlap(s), e.g. {hits[:5]}")
    rec = {"kind": DEV_KIND, "heldout_manifest_sha256": digest, "heldout_status": status,
           "heldout_label": ("PROVISIONAL: the held-out candidate superset <redacted>, not the custodian's seal"
                             if status == "provisional" else "sealed held-out manifest (published digest)"),
           "n_heldout": len(held_ids), "training_files": training["files"], "n_training_ids": len(training["ids"]),
           "dev_ids_sha256": _digest(sorted(it["item_id"] for it in items)), "families": fam_rec}
    rec["self_digest"] = _digest(rec)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("attest")
    s.add_argument("--train-ids", required=True, help="one problem id per line")
    s.add_argument("--heldout", required=True)
    s.add_argument("--heldout-sha256", required=True)
    s.add_argument("--families", required=True, help="JSON {problem_id: family} covering train and held-out ids")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ids = [l.strip() for l in Path(a.train_ids).read_text().splitlines() if l.strip()]
    try:
        att = attest(ids, a.heldout, a.heldout_sha256, json.loads(Path(a.families).read_text()), a.out)
    except IsolationError as e:
        raise SystemExit(f"refusing: {e}") from None
    print(json.dumps({k: att[k] for k in ("n_heldout", "heldout_families", "train_ids_sha256", "self_digest")}
                     | {"n_train": len(att["train_ids"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
