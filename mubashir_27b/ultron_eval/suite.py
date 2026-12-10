"""Load and validate a frozen benchmark suite before any of it reaches a model or a scorer.

Every check here exists because its failure would silently corrupt a result:
  - manifest self-hash and per-file SHA-256 + record counts   (tampered / partially copied suite)
  - expected suite hash from the run spec                      (dataset mismatch between runs)
  - item schema, split, suite name, id format, variant linkage (malformed or misplaced items)
  - generator/prompt versions equal the code's task registry   (code drifted from the frozen data)
  - prompt == render(problem) under the current code           (template edited without a bump)
  - gold join is exact (no missing, no extra) and well-formed  (orphaned or mismatched answers)
  - the gold answer scores 1.0 under the current scorer        (scorer regression, format drift)

Items and gold are read separately: generation reads items only; gold is read by the scorer.
"""
import json
import os

from .common import canonical_json, sha256_hex
from .tasks import TASKS

SPLITS = ("dev", "test")

ITEM_FIELDS = {
    "item_id": str, "suite": str, "task": str, "family": str, "subcapability": str,
    "split": str, "level": int, "params": dict, "seed_parts": list,
    "generator_version": str, "prompt_version": str, "variant": int, "group_id": str,
    "problem": dict, "prompt": str,
}


class SuiteError(Exception):
    pass


def item_sha256(item):
    return sha256_hex(canonical_json(item))


def _gold_format_ok(task, problem, gold):
    if task in TASKS and TASKS[task].gold_check is not None:
        return TASKS[task].gold_check(problem, gold)
    if not isinstance(gold, dict):
        return False
    if task == "logic.zebra":
        grid, cats = gold.get("grid"), problem["attributes"]
        return (isinstance(grid, dict)
                and set(grid) == {str(h) for h in range(1, problem["houses"] + 1)}
                and all(isinstance(r, dict) and set(r) == set(cats)
                        and all(r[c] in cats[c] for c in cats) for r in grid.values()))
    if task == "logic.knights":
        roles = gold.get("roles")
        return (isinstance(roles, dict) and set(roles) == set(problem["people"])
                and all(r in ("knight", "knave") for r in roles.values()))
    if task.startswith("planning.blocksworld"):
        plan, opt = gold.get("reference_plan"), gold.get("optimal_length")
        return (isinstance(plan, list) and all(isinstance(a, str) for a in plan)
                and isinstance(opt, int) and opt == len(plan) and opt > 0)
    raise SuiteError(f"no gold format check for task {task!r}")


class Suite:
    def __init__(self, root, expected_sha256=None):
        self.root = root
        path = os.path.join(root, "manifest.json")
        try:
            with open(path, encoding="utf-8") as f:
                self.manifest = json.load(f)
        except (OSError, ValueError) as e:
            raise SuiteError(f"cannot read suite manifest {path}: {e}") from e
        m = self.manifest
        try:
            core = {k: m[k] for k in ("suite", "config", "files")}
            self.name, self.sha256 = m["suite"], m["suite_sha256"]
        except KeyError as e:
            raise SuiteError(f"manifest missing field {e}") from e
        if sha256_hex(canonical_json(core)) != self.sha256:
            raise SuiteError("manifest suite_sha256 does not match its own content")
        if expected_sha256 is not None and expected_sha256 != self.sha256:
            raise SuiteError(f"dataset mismatch: expected suite {expected_sha256[:12]}…, "
                             f"found {self.sha256[:12]}… at {root}")
        self.files = {e["path"]: e for e in m["files"]}
        self.tasks = sorted(m["config"]["tasks"])
        unknown = [t for t in self.tasks if t not in TASKS]
        if unknown:
            raise SuiteError(f"suite uses tasks unknown to this code: {unknown}")
        for t in self.tasks:
            v = m.get("versions", {}).get(t, {})
            want = {"generator": TASKS[t].generator_version, "prompt": TASKS[t].prompt_version}
            if v != want:
                raise SuiteError(f"version mismatch for {t}: suite {v}, code {want}")

    # ------------------------------------------------------------ raw file access

    def _read(self, rel):
        entry = self.files.get(rel)
        if entry is None:
            raise SuiteError(f"{rel} is not listed in the manifest")
        with open(os.path.join(self.root, rel), "rb") as f:
            data = f.read()
        if sha256_hex(data) != entry["sha256"]:
            raise SuiteError(f"hash mismatch for {rel}: file was modified or corrupted")
        try:
            recs = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        except ValueError as e:
            raise SuiteError(f"{rel}: invalid JSONL: {e}") from e
        if len(recs) != entry["n"]:
            raise SuiteError(f"{rel}: {len(recs)} records, manifest says {entry['n']}")
        return recs

    def _files_for(self, split, tasks, variants, kind):
        if split not in SPLITS:
            raise SuiteError(f"unknown split {split!r}")
        tasks = self.tasks if tasks is None else sorted(tasks)
        missing = [t for t in tasks if t not in self.tasks]
        if missing:
            raise SuiteError(f"tasks not in suite {self.name}: {missing}")
        rels = []
        for t in tasks:
            rels.append(f"{split}/{t}.{kind}.jsonl")
            v = f"{split}/{t}.variants.{kind}.jsonl"
            if variants and v in self.files:
                rels.append(v)
        return rels

    # ------------------------------------------------------------ items (no answers)

    def items(self, split, tasks=None, variants=True):
        """Validated items for a selection, in deterministic item_id order."""
        out, seen = [], set()
        for rel in self._files_for(split, tasks, variants, "items"):
            for item in self._read(rel):
                self._check_item(item, split, rel)
                if item["item_id"] in seen:
                    raise SuiteError(f"duplicate item_id {item['item_id']}")
                seen.add(item["item_id"])
                out.append(item)
        return sorted(out, key=lambda i: i["item_id"])

    def _check_item(self, item, split, rel):
        iid = item.get("item_id", "?")
        for k, typ in ITEM_FIELDS.items():
            if not isinstance(item.get(k), typ) or (typ is int and isinstance(item[k], bool)):
                raise SuiteError(f"{rel}: item {iid} field {k!r} missing or not {typ.__name__}")
        task = TASKS[item["task"]] if item["task"] in TASKS else None
        if task is None or item["task"] not in self.tasks or not rel.startswith(f"{split}/{item['task']}."):
            raise SuiteError(f"{rel}: item {iid} has task {item['task']!r} in the wrong file")
        checks = [
            (item["suite"] == self.name, "suite name"),
            (item["split"] == split, "split"),
            (iid.startswith(f"{item['task']}/{split}/"), "id format"),
            ((item["family"], item["subcapability"]) == (task.family, task.subcapability), "family"),
            ((item["generator_version"], item["prompt_version"])
             == (task.generator_version, task.prompt_version), "versions"),
            ((item["variant"] == 0 and item["group_id"] == iid)
             or (item["variant"] > 0 and iid == f"{item['group_id']}#v{item['variant']}"),
             "variant linkage"),
            (item["prompt"].strip() != "", "empty prompt"),
        ]
        for ok, what in checks:
            if not ok:
                raise SuiteError(f"{rel}: item {iid} failed check: {what}")
        if task.tools is not None and item.get("tools") != task.tools(item["problem"]):
            raise SuiteError(f"{rel}: item {iid} tool list differs from tools(problem)")
        if task.tools is None and "tools" in item:
            raise SuiteError(f"{rel}: item {iid} has a tool list but its task takes none")
        if task.render(item["problem"]) != item["prompt"]:
            raise SuiteError(f"{rel}: item {iid} prompt differs from render(problem) under the "
                             f"current code: template changed without a prompt_version bump?")

    # ------------------------------------------------------------ gold (scoring only)

    def gold(self, split, items, variants=True, self_check=True):
        """{item_id: gold} for exactly the given items; verifies the join and the answer format."""
        tasks = sorted({i["task"] for i in items})
        by_id = {}
        for rel in self._files_for(split, tasks, variants, "gold"):
            for g in self._read(rel):
                if set(g) != {"item_id", "gold"}:
                    raise SuiteError(f"{rel}: malformed gold record {str(g)[:80]}")
                if g["item_id"] in by_id:
                    raise SuiteError(f"{rel}: duplicate gold for {g['item_id']}")
                by_id[g["item_id"]] = g
        wanted = {i["item_id"] for i in items}
        missing = sorted(wanted - set(by_id))
        if missing:
            raise SuiteError(f"no gold for {len(missing)} item(s), e.g. {missing[0]}")
        extra = sorted(set(by_id) - wanted)
        if extra:
            raise SuiteError(f"{len(extra)} gold record(s) without an item, e.g. {extra[0]}")
        out = {}
        for item in items:
            g = by_id[item["item_id"]]
            if not _gold_format_ok(item["task"], item["problem"], g["gold"]):
                raise SuiteError(f"gold for {item['item_id']} has the wrong format")
            if self_check and TASKS[item["task"]].gold_response is not None:
                task = TASKS[item["task"]]
                r = task.score(item["problem"], g["gold"], task.gold_response(item["problem"], g["gold"]))
                if r["score"] != 1.0:
                    raise SuiteError(f"gold answer for {item['item_id']} does not score 1.0")
            out[item["item_id"]] = g["gold"]
        return out
