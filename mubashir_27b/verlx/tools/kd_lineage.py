#!/usr/bin/env python3
"""PROPOSED training-side data lineage manifest (Phase 5.9: Astra C1-06, pre-registration amendment section 6 actions
O-4 / O-5, freeze gate G4). Nothing here is approved or frozen; the manifest kind says PROPOSED.

    kd_lineage.py build  [--attestation iso.json ...] [--clearance c.json ...] [--rows pool.jsonl ...]
                         [--statements public.jsonl ...] [--families families.json ...] [--ids train_ids.txt ...]
                         --out LINEAGE.json
        ONE manifest of every training-side problem the inputs name: problem id, normalised id, contest family,
        public-statement digest (null when no statement was given) and the sources naming it. Write-once (O_EXCL),
        read-only, self-digested (sha256 of the canonical JSON without self_digest, as isolation.py).
    kd_lineage.py verify --manifest LINEAGE.json [--base DIR]
        Recomputes the self digest and every source digest (relative source paths resolve against --base, else cwd).
    kd_lineage.py check  --manifest LINEAGE.json --sealed FAMILIES.jsonl [--out report.json]
        The manifest against the custodian's sealed family list (rows of item_id and family ONLY; any other key is
        refused, so no sealed statement or test can be read here). Reports id, normalised-id and family overlap.
        Exit 2 on any hit. Prints counts and training-side problem ids only; sealed ids and family labels are never
        printed or written.

Input roles and what each contributes
    attestation  kd-isolation-attestation-v1 (isolation.py): self digest and train_ids_sha256 checked exactly as
                 isolation.load; the held-out digest it names is NOT compared (that is isolation.require's job).
                 Names every train id.
    clearance    leakage clearance (clearance.py): entries "<problem_id>:<ids sha>" name the problem; a file with a
                 self_digest (schema 2) must verify. A clearance with hits still names its problems (lineage, not
                 admission).
    rows         JSONL rows with problem_id / item_id (candidates, selected, pool, public rows): a row's contest_id
                 gives the family cf-contest:<contest_id>, a canon_key gives the normalised id, a statement or
                 statement_sha256 gives the statement digest. Rows carrying hidden-material keys are refused.
    statements   public-statement JSONL: rows may carry ONLY problem_id and statement (kd_traces.py --statements rule).
    families     JSON {problem_id: family}; supplies families only, never names a training problem.
    ids          one problem id per line (train_ids.txt).

Normalised id: the row's canon_key when any row gives one; otherwise NFKC, strip, lower-case of problem_id.
Family: the families JSON entry, else cf-contest:<contest_id> from a row; both given and different is an error; a
problem with neither is a hard error (complete coverage, as isolation.attest).

Held-out guard: every build input is refused BY NAME before any file is opened when its basename contains heldout,
sealed, exclusion_superset, items.codeforces or lcb_problems, or is exactly problems.jsonl (the screen-inputs file
that holds hidden tests). The guard does not apply to `check --sealed`, which is the custodian's family list by design.

Limits: the tool cannot prove that the inputs given are the complete training side (C1-06: checks against supplied
exclusions do not prove the supplied union is complete); families are contest-level, mirror-contest aliases (O-14)
are open; `check` compares ids and families only, never content digests of sealed items.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from verlx_harness.kd import isolation as ISO  # noqa: E402

KIND = "kd-lineage-v1 PROPOSED"
CHECK_KIND = "kd-lineage-check-v1 PROPOSED"
ROLES = ("attestation", "clearance", "rows", "statements", "families", "ids")
HELDOUT_NAME_PARTS = ("heldout", "sealed", "exclusion_superset", "items.codeforces", "lcb_problems")
HELDOUT_NAMES = ("problems.jsonl",)
# = tools/kd_pool.py FORBIDDEN_FIELDS (kept local: this tool imports only the isolation module)
HIDDEN_KEYS = ("tests", "hidden_tests", "private_test_cases", "solutions", "reference_solution")
STATEMENT_KEYS = {"problem_id", "statement"}
SEALED_KEYS = {"item_id", "family"}
NORMALISED_ID_RULE = "canon_key from a row when present; else NFKC, strip, lower of problem_id"
STATEMENT_DIGEST_RULE = "sha256 of the utf-8 statement (isolation.statement_sha256)"


class LineageError(RuntimeError):
    pass


def digest(obj) -> str:
    """sha256 of the canonical JSON (sorted keys, compact separators): identical to isolation._digest, so a lineage
    manifest, an attestation and a schema-2 clearance are digested by one rule."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def normalise_id(pid: str) -> str:
    return unicodedata.normalize("NFKC", pid).strip().lower()


def guard_name(path) -> None:
    """Refuse held-out / hidden-material files by basename, before anything is opened."""
    name = Path(path).name.lower()
    if name in HELDOUT_NAMES or any(part in name for part in HELDOUT_NAME_PARTS):
        raise LineageError(f"refusing by name (held-out or hidden material is never a lineage input): {path}")


def _rows(raw: bytes, path) -> list:
    out = []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict):
            raise LineageError(f"{path}: line {n} is not a JSON object")
        out.append(r)
    if not out:
        raise LineageError(f"{path}: no row")
    return out


def _set_once(store: dict, pid: str, value: str, path, what: str) -> None:
    old = store.get(pid)
    if old is not None and old != value:
        raise LineageError(f"{path}: {what} for {pid} differs from another input ({old!r} vs {value!r})")
    store[pid] = value


def build(inputs: dict, out_path) -> dict:
    """inputs: {role: [paths]} with roles from ROLES. Returns the manifest written to out_path (write-once)."""
    paths = [(role, str(p)) for role in ROLES for p in (inputs.get(role) or [])]
    unknown = sorted(set(inputs) - set(ROLES))
    if unknown:
        raise LineageError(f"unknown input role(s) {unknown}")
    if not paths:
        raise LineageError("no input given")
    for _, p in paths:                      # by name, before any open
        guard_name(p)
    out = Path(out_path)
    if out.exists():
        raise LineageError(f"{out} exists; lineage manifests are write-once")
    sources, named, fam_rows, fam_json, canon, stmt = [], {}, {}, {}, {}, {}

    def name(pid, path):
        if not isinstance(pid, str) or not pid.strip():
            raise LineageError(f"{path}: an empty or non-string problem id")
        named.setdefault(pid, set()).add(path)

    for role, p in paths:
        raw = Path(p).read_bytes()
        sources.append({"path": p, "role": role, "sha256": hashlib.sha256(raw).hexdigest()})
        if role == "attestation":
            att = json.loads(raw)
            body = {k: v for k, v in att.items() if k != "self_digest"}
            if att.get("kind") != ISO.KIND or att.get("self_digest") != digest(body):
                raise LineageError(f"{p}: not an intact isolation attestation")
            if att.get("train_ids_sha256") != digest(att.get("train_ids")):
                raise LineageError(f"{p}: train id list altered")
            for i in att["train_ids"]:
                name(i, p)
        elif role == "clearance":
            d = json.loads(raw)
            if not isinstance(d, dict) or not isinstance(d.get("cleared"), list):
                raise LineageError(f"{p}: not a clearance (no cleared list)")
            if d.get("schema") == 2 or "self_digest" in d:
                body = {k: v for k, v in d.items() if k != "self_digest"}
                if d.get("self_digest") != digest(body):
                    raise LineageError(f"{p}: clearance self digest does not verify (edited, or schema 2 unsigned)")
            if not d["cleared"]:
                raise LineageError(f"{p}: clearance names no problem")
            for e in d["cleared"]:
                if not isinstance(e, str) or ":" not in e:
                    raise LineageError(f"{p}: a cleared entry is not '<problem_id>:<ids sha>'")
                name(e.rsplit(":", 1)[0], p)
        elif role == "rows":
            for r in _rows(raw, p):
                hidden = [k for k in HIDDEN_KEYS if k in r]
                if hidden:
                    raise LineageError(f"{p}: a row carries hidden-material key(s) {hidden}; refused")
                pid = r.get("problem_id") if r.get("problem_id") is not None else r.get("item_id")
                if pid is None:
                    raise LineageError(f"{p}: a row without problem_id / item_id")
                name(pid, p)
                if r.get("contest_id") not in (None, ""):
                    _set_once(fam_rows, pid, f"cf-contest:{r['contest_id']}", p, "contest family")
                if r.get("canon_key") not in (None, ""):
                    _set_once(canon, pid, str(r["canon_key"]), p, "canon_key")
                if isinstance(r.get("statement"), str):
                    _set_once(stmt, pid, ISO.statement_sha256(r["statement"]), p, "statement digest")
                if isinstance(r.get("statement_sha256"), str):
                    _set_once(stmt, pid, r["statement_sha256"], p, "statement digest")
        elif role == "statements":
            for r in _rows(raw, p):
                extra = sorted(set(r) - STATEMENT_KEYS)
                if extra:
                    raise LineageError(f"{p}: statement rows may carry only problem_id and statement; found {extra[:3]}")
                if set(r) != STATEMENT_KEYS or not isinstance(r["statement"], str):
                    raise LineageError(f"{p}: a statement row needs problem_id and a string statement")
                name(r["problem_id"], p)
                _set_once(stmt, r["problem_id"], ISO.statement_sha256(r["statement"]), p, "statement digest")
        elif role == "families":
            d = json.loads(raw)
            if not isinstance(d, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in d.items()):
                raise LineageError(f"{p}: families must be a JSON object {{problem_id: family}}")
            for k, v in d.items():
                _set_once(fam_json, k, v, p, "family")
        elif role == "ids":
            ids = [l.strip() for l in raw.decode("utf-8").splitlines() if l.strip()]
            if not ids:
                raise LineageError(f"{p}: no id")
            for i in ids:
                name(i, p)
    if not named:
        raise LineageError("the inputs name no training problem")
    problems, nofam = [], []
    for pid in sorted(named):
        fj, fr = fam_json.get(pid), fam_rows.get(pid)
        if fj is not None and fr is not None and fj != fr:
            raise LineageError(f"{pid}: families JSON says {fj!r}, its row contest says {fr!r}")
        fam = fj if fj is not None else fr
        if fam is None:
            nofam.append(pid)
            continue
        problems.append({"problem_id": pid, "normalised_id": canon.get(pid) or normalise_id(pid), "family": fam,
                         "statement_sha256": stmt.get(pid), "sources": sorted(named[pid])})
    if nofam:
        raise LineageError(f"{len(nofam)} problem(s) have no family (families JSON or a row contest_id is required "
                           f"for every problem), e.g. {nofam[:5]}")
    man = {"kind": KIND, "status": "PROPOSED: not approved, not frozen",
           "normalised_id_rule": NORMALISED_ID_RULE, "statement_sha256_rule": STATEMENT_DIGEST_RULE,
           "sources": sorted(sources, key=lambda s: (s["role"], s["path"])), "n_sources": len(sources),
           "n_problems": len(problems), "n_families": len({x["family"] for x in problems}),
           "n_with_statement": sum(1 for x in problems if x["statement_sha256"]), "problems": problems}
    man["self_digest"] = digest(man)
    data = json.dumps(man, sort_keys=True, indent=1).encode()
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)       # write-once, read-only
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return man


def load_manifest(path) -> dict:
    m = json.loads(Path(path).read_text())
    if not isinstance(m, dict):
        raise LineageError(f"{path}: not a lineage manifest")
    body = {k: v for k, v in m.items() if k != "self_digest"}
    if m.get("kind") != KIND or m.get("self_digest") != digest(body):
        raise LineageError(f"{path}: not an intact lineage manifest (edited, or not one)")
    ids = [p["problem_id"] for p in m["problems"]]
    if ids != sorted(set(ids)) or len(ids) != m.get("n_problems"):
        raise LineageError(f"{path}: problems are not unique and sorted by id")
    return m


def verify(path, base=None) -> dict:
    """Self digest plus every source digest. 'problems' lists the sources that are missing or changed."""
    m = load_manifest(path)
    bad = []
    for s in m["sources"]:
        p = Path(s["path"])
        if base and not p.is_absolute():
            p = Path(base) / p
        if not p.is_file():
            bad.append({"path": s["path"], "problem": "missing"})
        elif sha_file(p) != s["sha256"]:
            bad.append({"path": s["path"], "problem": "changed"})
    return {"manifest": str(path), "self_digest": m["self_digest"], "n_sources": len(m["sources"]),
            "n_problems": m["n_problems"], "ok": not bad, "problems": bad}


def load_sealed(path) -> tuple:
    """(rows, file sha256). Rows carry exactly item_id and family; anything else is refused unread."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8")
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    if not rows:
        raise LineageError(f"{path}: the sealed family list is empty (an empty list would pass trivially)")
    for r in rows:
        if not isinstance(r, dict) or set(r) != SEALED_KEYS:
            raise LineageError(f"{path}: sealed rows must carry exactly item_id and family; other keys are refused")
        if not isinstance(r["item_id"], str) or not isinstance(r["family"], str) or not r["item_id"]:
            raise LineageError(f"{path}: item_id and family must be non-empty strings")
    return rows, hashlib.sha256(raw).hexdigest()


def check(manifest_path, sealed_path) -> dict:
    """Overlap by id, by normalised id (NFKC/strip/lower on both sides, also over the manifest's canon_key) and by
    family. The report names training-side problem ids only."""
    m = load_manifest(manifest_path)
    rows, ssha = load_sealed(sealed_path)
    s_ids = {r["item_id"] for r in rows}
    s_norm = {normalise_id(i) for i in s_ids}
    s_fam = {r["family"] for r in rows}
    id_hits, norm_hits, fam_hits = [], [], []
    for p in m["problems"]:
        pid = p["problem_id"]
        if pid in s_ids:
            id_hits.append(pid)
        if {normalise_id(pid), normalise_id(p["normalised_id"])} & s_norm:
            norm_hits.append(pid)
        if p["family"] in s_fam:
            fam_hits.append(pid)
    n_fam = len({p["family"] for p in m["problems"]} & s_fam)
    return {"kind": CHECK_KIND, "manifest_self_digest": m["self_digest"], "sealed_list_sha256": ssha,
            "n_sealed": len(s_ids), "n_sealed_families": len(s_fam), "n_problems": m["n_problems"],
            "overlap": {"id": {"n": len(id_hits), "training_ids": id_hits},
                        "normalised_id": {"n": len(norm_hits), "training_ids": norm_hits},
                        "family": {"n_families": n_fam, "n": len(fam_hits), "training_ids": fam_hits}},
            "ok": not (id_hits or norm_hits or fam_hits)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for role in ROLES:
        b.add_argument(f"--{role}", nargs="+", default=[], metavar="PATH")
    b.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--base", default=None, help="directory that relative source paths resolve against")
    c = sub.add_parser("check")
    c.add_argument("--manifest", required=True)
    c.add_argument("--sealed", required=True, help="custodian family list: rows of item_id and family only")
    c.add_argument("--out", default=None, help="write the report (write-once)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            man = build({r: getattr(a, r) for r in ROLES}, a.out)
            print(json.dumps({k: man[k] for k in ("kind", "n_sources", "n_problems", "n_families", "n_with_statement",
                                                   "self_digest")}))
            return 0
        if a.cmd == "verify":
            rep = verify(a.manifest, a.base)
            print(json.dumps(rep, sort_keys=True))
            return 0 if rep["ok"] else 1
        rep = check(a.manifest, a.sealed)
        text = json.dumps(rep, sort_keys=True, indent=1)
        if a.out:
            fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
            with os.fdopen(fd, "w") as f:
                f.write(text)
        print(text)
        return 0 if rep["ok"] else 2
    except LineageError as e:
        raise SystemExit(f"refusing: {e}") from None
    except FileExistsError as e:
        raise SystemExit(f"refusing: {e} (write-once)") from None


if __name__ == "__main__":
    raise SystemExit(main())
