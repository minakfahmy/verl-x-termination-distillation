"""Build a frozen, versioned benchmark suite from a config.

    python3 -B -m ultron_eval.build CONFIG_JSON OUT_DIR

Layout written (OUT_DIR must not exist; every file is made read-only):
  OUT_DIR/<split>/<task>.items.jsonl          prompts + public problem data (no answers)
  OUT_DIR/<split>/<task>.gold.jsonl           answers, joined by item_id only at scoring time
  OUT_DIR/<split>/<task>.variants.*.jsonl     consistency variants (same puzzle, new surface)
  OUT_DIR/manifest.json

Seeds: seed_parts = (global_seed, task, split, level_index, index, attempt). ``attempt`` advances
only when a generated problem duplicates the structure of an earlier one (dev is built before
test), so dev and test are disjoint by construction.
"""
import json
import os
import platform
import stat
import sys
import time

from .common import canonical_json, sha256_hex, write_jsonl
from .tasks import TASKS

SPLITS = ("dev", "test")
CODE_DIR = os.path.dirname(os.path.abspath(__file__))


def code_sha256():
    parts = []
    for root, dirs, files in os.walk(CODE_DIR):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(root, f)
                with open(p, "rb") as fh:
                    parts.append(os.path.relpath(p, CODE_DIR) + "\0" + sha256_hex(fh.read()))
    return sha256_hex("\n".join(parts))


def build(config, out_dir, log=print):
    if os.path.exists(out_dir):
        raise FileExistsError(f"refusing to overwrite {out_dir}")
    seen = set()
    files, counts = [], {}
    for task_name in sorted(config["tasks"]):
        tc, task = config["tasks"][task_name], TASKS[task_name]
        n_var = config.get("variants", {}).get(task_name, 0)
        for split in SPLITS:
            items, golds, v_items, v_golds = [], [], [], []
            for li, params in enumerate(tc["levels"]):
                t0 = time.time()
                for i in range(tc["per_level"][split]):
                    for attempt in range(1000):
                        seed_parts = (config["global_seed"], task_name, split, li, i, attempt)
                        problem, gold = task.generate(seed_parts, **params)
                        key = sha256_hex(canonical_json([task_name, task.structure_key(problem)]))
                        if key not in seen:
                            seen.add(key)
                            break
                    else:
                        raise RuntimeError(f"could not find a fresh {task_name} item")
                    item_id = f"{task_name}/{split}/L{li}/{i:03d}"
                    item = {
                        "item_id": item_id, "suite": config["suite"], "task": task_name,
                        "family": task.family, "subcapability": task.subcapability,
                        "split": split, "level": li, "params": params,
                        "seed_parts": list(seed_parts),
                        "generator_version": task.generator_version,
                        "prompt_version": task.prompt_version,
                        "variant": 0, "group_id": item_id,
                        "problem": problem, "prompt": task.render(problem),
                    }
                    if task.tools is not None:          # B5C tool use: native tool list
                        item["tools"] = task.tools(problem)
                    items.append(item)
                    golds.append({"item_id": item_id, "gold": gold})
                    for v in range(1, n_var + 1):
                        vp, vg = task.make_variant(problem, gold, seed_parts + ("variant", v))
                        vid = f"{item_id}#v{v}"
                        v_items.append(dict(item, item_id=vid, variant=v, problem=vp,
                                            prompt=task.render(vp)))
                        v_golds.append({"item_id": vid, "gold": vg})
                log(f"{task_name} {split} L{li} {params}: {tc['per_level'][split]} items "
                    f"in {time.time() - t0:.1f}s")
            groups = [("items", items), ("gold", golds)]
            if n_var:
                groups += [("variants.items", v_items), ("variants.gold", v_golds)]
            for kind, recs in groups:
                rel = f"{split}/{task_name}.{kind}.jsonl"
                digest = write_jsonl(os.path.join(out_dir, rel), recs)
                files.append({"path": rel, "sha256": digest, "n": len(recs)})
            counts.setdefault(task_name, {})[split] = len(items)

    core = {"suite": config["suite"], "config": config,
            "files": sorted(files, key=lambda f: f["path"])}
    manifest = dict(core)
    manifest.update({
        "suite_sha256": sha256_hex(canonical_json(core)),
        "counts": counts,
        "versions": {t: {"generator": TASKS[t].generator_version, "prompt": TASKS[t].prompt_version}
                     for t in sorted(config["tasks"])},
        "code_sha256": code_sha256(),
        "built_with": {"python": platform.python_version(), "host": platform.node()},
        "built_unix": int(time.time()),
        "heldout_policy": config.get("heldout_policy"),
    })
    path = os.path.join(out_dir, "manifest.json")
    with open(path, "x") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    for root, _, fs in os.walk(out_dir):
        for f in fs:
            os.chmod(os.path.join(root, f), stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return manifest


def main(argv):
    with open(argv[0]) as f:
        config = json.load(f)
    m = build(config, argv[1])
    print(json.dumps({"suite_sha256": m["suite_sha256"], "counts": m["counts"],
                      "code_sha256": m["code_sha256"]}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
