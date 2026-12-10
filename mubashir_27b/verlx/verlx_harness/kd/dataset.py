"""Coding-data ingestion and verification bookkeeping for the S/D1/D2 study (report sections 4, 6.7, 7).

Pipeline order (tools/kd_data.py drives it):
  1. provenance   every source gets a ProvenanceRecord (url, revision, licence SPDX id + evidence hash, file hash)
  2. licences     allow-list; unknown or non-commercial licences are refused unless explicitly allowed
  3. forbidden    held-out benchmark sources (and their solutions) are refused as training data by name
  4. dedup        exact (normalised statement hash) and near-duplicate (MinHash over word 5-grams)
  5. families     union of declared family keys and near-duplicate edges (union-find)
  6. split        family-disjoint, deterministic (salted hash of the family id)
  7. contamination word 13-gram screen of training items against every evaluation / previously evaluated text
  8. matched arms  one selection shared by S, D1, D2 (D2 differs only in its stop), manifests with hashes
  9. eval manifest write-once, read-only, content-hashed; verification refuses any change

Sealed final test items are created and held by the human test custodian, never by this code's operators;
write_eval_manifest is the tool the custodian runs. CPU tests use synthetic items only.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import stat
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path


class DataError(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---- 1-3. provenance, licences, forbidden sources ----------------------------------------------------------
ALLOWED_LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0",
                    "Unlicense", "ISC", "Python-2.0"}
NONCOMMERCIAL = {"CC-BY-NC-4.0", "CC-BY-NC-SA-4.0"}
# Held out (evaluated in P2/P3, Terminal-Bench, SWE-bench Pro, AgentDyn) or standard test sets: never training data.
FORBIDDEN_SOURCES = (r"swe[-_ ]?bench", r"terminal[-_ ]?bench", r"agentdyn", r"humaneval", r"mbpp.*test",
                     r"livecodebench.*(test|eval)", r"\bp2\b|\bp3\b|ultron[-_ ]eval", r"codeforces.*held[-_ ]?out")


@dataclass
class ProvenanceRecord:
    source_id: str
    name: str
    url: str
    revision: str
    license: str
    license_evidence_sha256: str
    retrieved: str
    files_sha256: dict = field(default_factory=dict)
    n_items: int = 0
    notes: str = ""

    def sha256(self) -> str:
        return sha256_bytes(canon(asdict(self)))


def check_license(rec: ProvenanceRecord, allow_noncommercial: bool = False) -> str:
    lic = rec.license.strip()
    if lic in ALLOWED_LICENSES:
        return "allowed"
    if lic in NONCOMMERCIAL:
        if allow_noncommercial:
            return "allowed_noncommercial"
        raise DataError(f"{rec.source_id}: licence {lic} is non-commercial; needs an explicit owner decision")
    raise DataError(f"{rec.source_id}: licence {lic!r} not on the allow-list (unknown licences are refused)")


def check_not_forbidden(rec: ProvenanceRecord) -> None:
    hay = f"{rec.source_id} {rec.name} {rec.url}".lower()
    for pat in FORBIDDEN_SOURCES:
        if re.search(pat, hay):
            raise DataError(f"{rec.source_id}: matches held-out benchmark pattern {pat!r}; not usable for training")


# ---- 4. normalisation and duplicates -------------------------------------------------------------------------
_WS = re.compile(r"\s+")
_TOK = re.compile(r"\w+")


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    return _WS.sub(" ", t).strip()


def words(text: str) -> list:
    return _TOK.findall(normalise(text))


def shingles(text: str, n: int = 5) -> set:
    w = words(text)
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


_P = (1 << 61) - 1


def _h(s, seed):
    return int.from_bytes(hashlib.blake2b(repr(s).encode(), digest_size=8, salt=seed.to_bytes(8, "little")).digest(),
                          "little")


class MinHash:
    """Deterministic MinHash + LSH banding (b bands x r rows). Candidate pairs are confirmed by exact Jaccard."""

    def __init__(self, num_perm: int = 64, bands: int = 16, seed: int = 1):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.k, self.b, self.r = num_perm, bands, num_perm // bands
        rng = random.Random(seed)
        self.ab = [(rng.randrange(1, _P), rng.randrange(0, _P)) for _ in range(num_perm)]

    def signature(self, sh: set) -> tuple:
        if not sh:
            return tuple([_P] * self.k)
        base = [_h(s, 0) for s in sh]
        return tuple(min((a * x + b) % _P for x in base) for a, b in self.ab)

    def candidate_pairs(self, sigs: dict) -> set:
        buckets = {}
        for key, sig in sigs.items():
            for band in range(self.b):
                h = (band, sig[band * self.r:(band + 1) * self.r])
                buckets.setdefault(h, []).append(key)
        pairs = set()
        for ks in buckets.values():
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    pairs.add(tuple(sorted((ks[i], ks[j]))))
        return pairs


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def find_duplicates(items: list, text_key: str = "statement", threshold: float = 0.8) -> dict:
    """{"exact": [[ids]], "near": [(id_a, id_b, jaccard)]}. Items: dicts with "item_id" and text_key."""
    by_hash = {}
    for it in items:
        by_hash.setdefault(sha256_bytes(" ".join(words(it[text_key])).encode()), []).append(it["item_id"])  # case,
        # whitespace and punctuation-insensitive
    exact = [sorted(v) for v in by_hash.values() if len(v) > 1]
    sh = {it["item_id"]: shingles(it[text_key]) for it in items}
    mh = MinHash()
    sigs = {k: mh.signature(v) for k, v in sh.items()}
    near = []
    for a, b in sorted(mh.candidate_pairs(sigs)):
        j = jaccard(sh[a], sh[b])
        if j >= threshold:
            near.append((a, b, round(j, 4)))
    return {"exact": sorted(exact), "near": near}


# ---- 5-6. families and the family-disjoint split ------------------------------------------------------------
class UnionFind:
    def __init__(self, keys):
        self.p = {k: k for k in keys}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def assign_families(items: list, dups: dict) -> dict:
    """item_id -> family id. Declared "family_key"s (same contest problem, variants, translations) and every
    exact/near duplicate pair are merged, so no family straddles the split."""
    uf = UnionFind([it["item_id"] for it in items])
    by_key = {}
    for it in items:
        for k in it.get("family_keys", []):
            by_key.setdefault(k, []).append(it["item_id"])
    for ids in by_key.values():
        for x in ids[1:]:
            uf.union(ids[0], x)
    for grp in dups["exact"]:
        for x in grp[1:]:
            uf.union(grp[0], x)
    for a, b, _ in dups["near"]:
        uf.union(a, b)
    return {it["item_id"]: "fam:" + uf.find(it["item_id"]) for it in items}


def family_split(families: dict, fractions: dict, salt: str) -> dict:
    """item_id -> split name. Deterministic in (family id, salt); every item of a family lands in one split."""
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise DataError("split fractions must sum to 1")
    names = sorted(fractions)
    out = {}
    for item, fam in families.items():
        u = int(hashlib.sha256(f"{salt}|{fam}".encode()).hexdigest()[:15], 16) / 16 ** 15
        acc = 0.0
        for n in names:
            acc += fractions[n]
            if u < acc:
                out[item] = n
                break
        else:
            out[item] = names[-1]
    return out


def check_family_disjoint(families: dict, split: dict) -> None:
    seen = {}
    for item, fam in families.items():
        s = split[item]
        if seen.setdefault(fam, s) != s:
            raise DataError(f"family {fam} appears in splits {seen[fam]} and {s}")


# ---- 7. contamination ----------------------------------------------------------------------------------------
def ngrams13(text: str, n: int = 13) -> set:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def contamination_screen(train: list, reference_texts: dict, n: int = 13, keys=("statement", "solution")) -> dict:
    """Flag training items sharing any word n-gram with a reference text (evaluation items and everything ever
    evaluated: P2/P3/TB/SWE-Pro/AgentDyn). Returns {item_id: [reference ids]}; callers drop flagged items."""
    index = {}
    for rid, txt in reference_texts.items():
        for g in ngrams13(txt, n):
            index.setdefault(g, set()).add(rid)
    flagged = {}
    for it in train:
        hits = set()
        for k in keys:
            for g in ngrams13(it.get(k) or "", n):
                hits |= index.get(g, set())
        if hits:
            flagged[it["item_id"]] = sorted(hits)
    return flagged


# ---- 8. matched S / D1 / D2 datasets ---------------------------------------------------------------------------
def select_examples(pool: list, n: int, per_problem: int = 2, seed: int = 0) -> list:
    """Seeded selection of n verified examples, at most per_problem per problem. pool: dicts with "example_id",
    "problem_id", "split" == "train". Returned order is the training order seed for every arm."""
    bad = [e["example_id"] for e in pool if e.get("split") != "train"]
    if bad:
        raise DataError(f"non-training examples in the pool: {bad[:5]}")
    rng = random.Random(seed)
    order = sorted(pool, key=lambda e: e["example_id"])
    rng.shuffle(order)
    count, out = {}, []
    for e in order:
        if count.get(e["problem_id"], 0) >= per_problem:
            continue
        count[e["problem_id"]] = count.get(e["problem_id"], 0) + 1
        out.append(e)
        if len(out) == n:
            break
    if len(out) < n:
        raise DataError(f"pool too small: {len(out)} eligible examples for n = {n}")
    return out


def pool_sha256(pool: list) -> str:
    return sha256_bytes(canon(sorted((e["example_id"], e.get("seq_ids_sha256", "")) for e in pool)))


def examples_sha256(exs: list) -> str:
    """Content hash of an arm's examples in training order: id, token ids and prompt boundary (score_from)."""
    return sha256_bytes(canon([(x["example_id"], [int(i) for i in x["ids"]], int(x["score_from"])) for x in exs]))


def build_matched_arms(selected: list, pool: list, d2_examples: dict, stop_records: dict) -> dict:
    """{"S": (examples, manifest), "D1": ..., "D2": ...}. S and D1 are the verified examples as they are; D2 uses
    the stop-selected version of the SAME example (identical when unshortened). Checks D2 only shortens: its ids
    share the prefix up to t* + 1 with the original."""
    ids = [e["example_id"] for e in selected]
    psha = pool_sha256(pool)
    d2 = []
    for e in selected:
        x = d2_examples.get(e["example_id"])
        if x is None:
            raise DataError(f"{e['example_id']}: no D2 stop selection")
        r = stop_records[e["example_id"]]
        if r.t_star is not None and list(x["ids"][:r.t_star + 1]) != list(e["ids"][:r.t_star + 1]):
            raise DataError(f"{e['example_id']}: D2 example is not a shortening of the original reasoning")
        if r.t_star is not None and (x.get("stop_label_source") != "teacher_selected_verified"
                                     or r.q_T.get(str(r.t_star)) is None):
            # independent review 825d31c6 F1: a teacher-free (verification-only) stop must never enter A4 (D2) as teacher-selected
            raise DataError(f"{e['example_id']}: shortened D2 example was not teacher-selected "
                            f"(stop_label_source {x.get('stop_label_source')}, q_T at t* {r.q_T.get(str(r.t_star))})")
        if r.t_star is None and list(x["ids"]) != list(e["ids"]):
            raise DataError(f"{e['example_id']}: unshortened D2 example differs from D1")
        if x["score_from"] != e["score_from"]:
            raise DataError(f"{e['example_id']}: prompt boundary changed in D2")
        d2.append(x)
    out = {}
    for arm, exs in (("S", selected), ("D1", selected), ("D2", d2)):
        man = {"arm": arm, "example_ids": ids, "pool_sha256": psha,
               "examples_sha256": examples_sha256(exs), "require_content_hash": True,
               "tokens": sum(len(x["ids"]) - x["score_from"] for x in exs)}
        if arm == "D2":
            man["stop_records_sha256"] = sha256_bytes(canon(sorted(stop_records[i].record_sha256 for i in ids)))
            man["shortened"] = sum(1 for i in ids if stop_records[i].t_star is not None)
        out[arm] = (exs, man)
    return out


# ---- 9. immutable evaluation manifests ------------------------------------------------------------------------
def write_eval_manifest(path, items: list, meta: dict) -> str:
    """Write-once evaluation manifest (ids + content hashes + metadata), read-only, with a .sha256 sidecar.
    Publication is staged (both files written and fsynced under temporary names, then renamed body-then-sidecar, then
    the directory fsynced). A body without a sidecar is an interrupted publication: it is completed when its content is
    exactly what would be written, refused otherwise. Raises FileExistsError rather than overwrite a published pair."""
    path = Path(path)
    side = path.with_suffix(path.suffix + ".sha256")
    ids = [it["item_id"] for it in items]
    if len(set(ids)) != len(ids):
        raise DataError("duplicate item ids in the evaluation manifest")
    body = {"meta": meta, "items": [{"item_id": it["item_id"], "content_sha256": sha256_bytes(canon(it))}
                                    for it in sorted(items, key=lambda i: i["item_id"])]}
    data = json.dumps(body, indent=1, sort_keys=True).encode()
    digest = sha256_bytes(data)
    if side.exists():
        raise FileExistsError(f"evaluation manifest {path} already exists; manifests are immutable")
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(f"{path} exists with different content and no sidecar; resolve by hand")

    def stage(target: Path, payload: bytes):
        tmp = target.with_name("." + target.name + ".tmp")
        if tmp.exists():
            os.chmod(tmp, 0o644)
            tmp.unlink()
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    if not path.exists():
        stage(path, data)
    stage(side, f"{digest}  {path.name}\n".encode())
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return digest           # publish this digest outside the writer's control (pre-registration commit)


def verify_eval_manifest(path, items: list | None = None, expected_sha256: str | None = None) -> dict:
    """expected_sha256: the digest PUBLISHED outside the writer's control (the pre-registration commit). The
    sidecar alone only detects accidental change: anyone who can write the directory can replace both files."""
    path = Path(path)
    data = path.read_bytes()
    want = path.with_suffix(path.suffix + ".sha256").read_text().split()[0]
    if sha256_bytes(data) != want:
        raise DataError(f"evaluation manifest {path} changed (hash mismatch)")
    if expected_sha256 is not None and sha256_bytes(data) != expected_sha256:
        raise DataError(f"evaluation manifest {path} differs from the published digest")
    if path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
        raise DataError(f"evaluation manifest {path} is writable; it must stay read-only")
    body = json.loads(data)
    if items is not None:
        have = {it["item_id"]: sha256_bytes(canon(it)) for it in items}
        for e in body["items"]:
            if have.get(e["item_id"]) != e["content_sha256"]:
                raise DataError(f"evaluation item {e['item_id']} differs from the frozen manifest")
        if set(have) != {e["item_id"] for e in body["items"]}:
            raise DataError("evaluation item set differs from the frozen manifest")
    return body


def check_train_eval_disjoint(train: list, eval_manifest_body: dict, families: dict) -> None:
    """No training item may be an evaluation item or share a family with one."""
    ev = {e["item_id"] for e in eval_manifest_body["items"]}
    ev_fams = {families[i] for i in ev if i in families}
    for it in train:
        if it["item_id"] in ev:
            raise DataError(f"{it['item_id']} is an evaluation item")
        if families.get(it["item_id"]) in ev_fams:
            raise DataError(f"{it['item_id']} shares family {families[it['item_id']]} with an evaluation item")
