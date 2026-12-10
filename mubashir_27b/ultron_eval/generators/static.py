"""Items drawn from pinned public datasets (B1 download, data/manifests/datasets-b1.json).

Sampling rule (pre-declared, used for every static task): eligible records are ordered by
sha256(f"{global_seed}|{task}|{record_id}"); dev takes positions [0, dev), test takes
[dev, dev + n_test). Dev and test are therefore disjoint, and because the order is a hash order,
the test items' item_id order is a uniformly random permutation: if a GPU run is cut short by
its time limit, the unrun items are a random subset (protocol's scope-reduction rule).

Source files are read from $ULTRON_RAW_DIR (the datasets-b1 directory) and must match the
SHA-256 recorded in SOURCES before any record is used. Eligibility filters are listed per task.
"""
import ast
import json
import os
import re

from ..common import sha256_hex

GENERATOR_VERSION = "static-1"

SOURCES = {
    "humanevalplus": "raw/evalplus/humanevalplus/d32357cf319e/test.jsonl",
    "mbppplus": "derived/evalplus/mbppplus/b2d74c91837c/data/test-00000-of-00001-d5781c9c51e02795.jsonl",
    "cruxeval": "raw/cruxeval-org/cruxeval/b96af0450242/test.jsonl",
    "squad2": "derived/rajpurkar/squad_v2/3ffb306f725f/squad_v2/validation-00000-of-00001.jsonl",
    "ifeval": "raw/google/IFEval/966cd89545d6/ifeval_input_data.jsonl",
    "bfcl_simple": "raw/gorilla-llm/Berkeley-Function-Calling-Leaderboard/61fc0608cfd8/BFCL_v3_simple.json",
    "bfcl_multiple": "raw/gorilla-llm/Berkeley-Function-Calling-Leaderboard/61fc0608cfd8/BFCL_v3_multiple.json",
    "bfcl_parallel": "raw/gorilla-llm/Berkeley-Function-Calling-Leaderboard/61fc0608cfd8/BFCL_v3_parallel.json",
    "bfcl_irrelevance": "raw/gorilla-llm/Berkeley-Function-Calling-Leaderboard/61fc0608cfd8/BFCL_v3_irrelevance.json",
    "bfcl_simple_ans": "raw/gorilla-llm/Berkeley-Function-Calling-Leaderboard/61fc0608cfd8/possible_answer/BFCL_v3_simple.json",
    "bfcl_multiple_ans": "raw/gorilla-llm/Berkeley-Function-Calling-Leaderboard/61fc0608cfd8/possible_answer/BFCL_v3_multiple.json",
    "bfcl_parallel_ans": "raw/gorilla-llm/Berkeley-Function-Calling-Leaderboard/61fc0608cfd8/possible_answer/BFCL_v3_parallel.json",
}
_CACHE = {}


class SourceError(RuntimeError):
    pass


def expected_hashes():
    """sha256 per source from the B1 dataset manifest (raw files) or the derived-file manifest."""
    root = os.environ.get("ULTRON_RAW_DIR")
    if not root:
        raise SourceError("set ULTRON_RAW_DIR to the datasets-b1 directory")
    with open(os.path.join(root, "datasets-manifest.json")) as f:
        man = json.load(f)
    known = {}
    for d in man["datasets"]:
        for e in d["files"] + d.get("derived", []):
            known[e["path"].split("datasets-b1/")[-1]] = e["sha256"]
    return root, known


def _load_lines(key):
    if key in _CACHE:
        return _CACHE[key]
    root, known = expected_hashes()
    rel = SOURCES[key]
    path = os.path.join(root, rel)
    with open(path, "rb") as f:
        data = f.read()
    digest = sha256_hex(data)
    recs = [json.loads(l) for l in data.decode("utf-8").splitlines() if l.strip()]
    if rel.startswith("derived/"):
        _check_derived(root, known, rel, recs)        # provenance via the manifest-verified parquet
    else:
        want = known.get(rel)
        if want is None:
            raise SourceError(f"{rel} is not listed in the dataset manifest")
        if digest != want:
            raise SourceError(f"{rel}: sha256 {digest} != manifest {want}")
    _CACHE[key] = (recs, digest)
    return _CACHE[key]


DERIVED_KEYS = {"squad_v2": ("id", "question", "context"), "mbppplus": ("task_id", "prompt", "code")}


def _check_derived(root, known, rel, recs):
    """The derived JSONL must be a row-for-row copy of the raw parquet (whose hash the B1 manifest
    verifies). Needs pyarrow, i.e. only at build time on the build host."""
    raw = rel.replace("derived/", "raw/", 1)[: -len(".jsonl")] + ".parquet"
    if known.get(raw) is None:
        raise SourceError(f"no manifest entry for {raw}")
    with open(os.path.join(root, raw), "rb") as f:
        if sha256_hex(f.read()) != known[raw]:
            raise SourceError(f"{raw}: sha256 does not match the manifest")
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise SourceError("verifying derived files needs pyarrow (build host only)") from e
    rows = pq.read_table(os.path.join(root, raw)).to_pylist()
    fields = next(v for k, v in DERIVED_KEYS.items() if k in rel)
    if len(rows) != len(recs) or any(str(a[f]) != str(b[f]) for a, b in zip(rows, recs) for f in fields):
        raise SourceError(f"{rel} is not a faithful copy of {raw}")


def source_digests(keys):
    return {k: _load_lines(k)[1] for k in sorted(keys)}


def ordered(global_seed, task, records, rid):
    return sorted(records, key=lambda r: sha256_hex(f"{global_seed}|{task}|{rid(r)}"))


def position(seed_parts, dev):
    split, i = seed_parts[2], seed_parts[4]
    return i if split == "dev" else dev + i


def pick(seed_parts, dev, task, pool, rid):
    key = ("order", task, seed_parts[0], id(pool))
    if key not in _CACHE:
        _CACHE[key] = ordered(seed_parts[0], task, pool, rid)
    order = _CACHE[key]
    p = position(seed_parts, dev)
    if p >= len(order):
        raise SourceError(f"{task}: only {len(order)} eligible records")
    return order[p]


def _lit(x):
    return x if not isinstance(x, str) else ast.literal_eval(x)


# ---------------------------------------------------------------- per-source eligible pools

def humaneval_pool():
    k = ("pool", "humaneval")
    if k not in _CACHE:
        recs, _ = _load_lines("humanevalplus")
        _CACHE[k] = recs                      # eligibility (reference passes) is checked by the suite
    return _CACHE[k]


def crux_pool():
    from ..scorers.code import NOT_LITERAL, _literal
    k = ("pool", "crux")
    if k not in _CACHE:
        recs, _ = _load_lines("cruxeval")
        _CACHE[k] = [r for r in recs if _literal(r["output"]) is not NOT_LITERAL]
    return _CACHE[k]


def mbpp_pool():
    k = ("pool", "mbpp")
    if k not in _CACHE:
        recs, _ = _load_lines("mbppplus")
        out = []
        for r in recs:
            m = re.search(r"^def\s+(\w+)\s*\(", r["code"], re.M)
            if m and re.search(rf"\b{re.escape(m.group(1))}\(\*inp\)", r["test"]):    # script harness
                out.append(dict(r, entry_point=m.group(1)))
        _CACHE[k] = out
    return _CACHE[k]


def squad_pools():
    k = ("pool", "squad")
    if k not in _CACHE:
        recs, _ = _load_lines("squad2")
        ans, un = [], []
        for r in recs:
            a = _lit(r["answers"])
            texts = sorted(set(a["text"]))
            (ans if texts else un).append(dict(r, gold_answers=texts))
        _CACHE[k] = (ans, un)
    return _CACHE[k]


def ifeval_pool():
    from ..scorers.ifeval import UNSUPPORTED
    k = ("pool", "ifeval")
    if k not in _CACHE:
        recs, _ = _load_lines("ifeval")
        out = []
        for r in recs:
            ids, kws = _lit(r["instruction_id_list"]), _lit(r["kwargs"])
            if not any(i in UNSUPPORTED for i in ids):
                out.append(dict(r, ids=ids, kws=[{a: b for a, b in kw.items() if b is not None} for kw in kws]))
        _CACHE[k] = out
    return _CACHE[k]


def bfcl_pool(cat):
    from ..scorers import tools as T
    k = ("pool", "bfcl", cat)
    if k not in _CACHE:
        recs, _ = _load_lines(f"bfcl_{cat}")
        answers = {} if cat == "irrelevance" else {
            a["id"]: a for a in _load_lines(f"bfcl_{cat}_ans")[0]}
        out = []
        for r in recs:
            prob = {"id": r["id"], "category": cat, "question": r["question"][0][0]["content"],
                    "functions": r["function"]}
            gold = {"ground_truth": answers[r["id"]]["ground_truth"]} if cat != "irrelevance" else {"ground_truth": []}
            # eligibility: our checker accepts the dataset's own answer (4/800 do not; see tools.py)
            if T.score_tool(prob, gold, T.gold_response_tool(prob, gold))["score"] == 1.0:
                out.append((prob, gold))
        _CACHE[k] = out
    return _CACHE[k]
