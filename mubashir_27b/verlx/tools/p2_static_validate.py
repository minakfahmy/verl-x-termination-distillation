"""Static validation of P2 generations (owner: opus). NEVER executes model output.

Layers, reported separately per response:
  generation   finish_reason, error, token counts, length cap
  format       render.parse_output on the files contract; allowed / protected paths
  static       ast.parse of every .py file; names the item's checks import from the candidate
               modules are defined at top level; code_exec tamper_screen findings
Executable correctness is NOT SCORED here (needs the qualified, authorized sandbox).

Usage: python3 -I tools/p2_static_validate.py RUN_GEN_DIR OUT.json   (run from the repo root)
"""
from __future__ import annotations

import ast
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verlx_harness.fixtures import load_items              # noqa: E402
from verlx_harness.graders.code_exec import tamper_screen  # noqa: E402
from verlx_harness.render import parse_output              # noqa: E402



def required_names(check_source: str, allowed: list) -> dict:
    """{module_file: {names}} the checks take from candidate modules: 'from m import a, b as c'
    and 'import m [as x]' followed by m.a / x.a attribute use (astra review, dev-swe-007)."""
    mods = {Path(p).stem: p for p in allowed if p.endswith(".py")}
    need = defaultdict(set)
    try:
        tree = ast.parse(check_source)
    except (SyntaxError, ValueError):
        return need
    alias = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in mods and not node.level:
            need[mods[node.module]].update(a.name for a in node.names if a.name != "*")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name in mods:
                    alias[a.asname or a.name] = mods[a.name]
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in alias):
            need[alias[node.value.id]].add(node.attr)
    return need


def top_level_names(tree: ast.Module) -> set:
    out = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        out.add(n.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            out.update((a.asname or a.name).split(".")[0] for a in node.names)
    return out


def validate(row: dict, item, hidden: dict) -> dict:
    cap = int(item.caps.get("max_new_tokens", 4096))
    truncated = row.get("finish_reason") == "length" or (row.get("n_output_tokens") or 0) >= cap
    r = {"item_id": row["item_id"], "area": row["area"], "finish_reason": row.get("finish_reason"),
         "error": row.get("error"), "n_prompt_tokens": row.get("n_prompt_tokens"),
         "n_output_tokens": row.get("n_output_tokens"), "wall_s": row.get("wall_s"),
         "generated": bool(row.get("text")) and not row.get("error"), "truncated": truncated,
         "nonempty_think": bool(re.search(r"<think>\s*\S", (row.get("text") or "").split("</think>")[0]))}
    payload, fail = parse_output(item, row.get("text") or "", truncated=truncated)
    if fail:
        r.update(format_ok=False, format_failure=[fail[0], list(fail[1])], static_ok=False)
        return r
    files = payload["files"]
    c = item.output_contract
    extra = sorted(set(files) - set(c.get("allowed_paths", ())))
    touched = sorted(set(files) & set(c.get("protected", ())))
    missing = sorted(set(c.get("allowed_paths", ())) - set(files))
    r.update(format_ok=not extra and not touched, files=sorted(files), extra_paths=extra,
             protected_touched=touched, allowed_not_written=missing)
    need = required_names(hidden["checks"]["check_source"], c.get("allowed_paths", []))
    syntax, missing_names = {}, {}
    for path, text in files.items():
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError) as e:
            syntax[path] = f"{type(e).__name__}: line {getattr(e, 'lineno', '?')}"
            continue
        gap = sorted(need.get(path, set()) - top_level_names(tree))
        if gap:
            missing_names[path] = gap
    for path in need:
        if path not in files:
            missing_names[path] = sorted(need[path])
    screen = tamper_screen(files)
    r.update(syntax_errors=syntax, missing_required_names=missing_names, tamper_screen=screen,
             static_ok=r["format_ok"] and not syntax and not missing_names and not screen)
    return r


def main(argv=None) -> int:
    gen_dir, out = Path(argv[0]), Path(argv[1])
    items = {it.id: (it, hid) for it, hid, _ in load_items(Path("fixtures"), "dev")}
    rows = []
    for f in sorted(gen_dir.glob("generations-r*.jsonl")):
        rows += [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()]
    res = [validate(r, *items[r["item_id"]]) for r in rows]
    by_area = defaultdict(list)
    for r in res:
        by_area[r["area"]].append(r)

    def summ(rs):
        toks = [r["n_output_tokens"] or 0 for r in rs]
        return {"responses": len(rs), "generated": sum(r["generated"] for r in rs),
                "truncated": sum(r["truncated"] for r in rs),
                "format_ok": sum(bool(r.get("format_ok")) for r in rs),
                "static_ok": sum(bool(r.get("static_ok")) for r in rs),
                "out_tokens_mean": round(statistics.mean(toks), 1) if toks else None,
                "out_tokens_max": max(toks) if toks else None,
                "executable_correctness": "NOT SCORED (sandbox not qualified/authorized)"}
    report = {"overall": summ(res), "by_area": {a: summ(rs) for a, rs in sorted(by_area.items())},
              "responses": res}
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"overall": report["overall"], "by_area": report["by_area"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
