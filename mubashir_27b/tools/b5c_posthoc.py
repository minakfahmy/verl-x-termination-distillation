"""B5C POST-HOC scoring-ambiguity sensitivity analysis. NOT part of the pre-registered protocol.

The primary (pre-registered, frozen) scores are the ones in <run>/eval/scores.jsonl and are never
changed. This tool re-scores the same stored responses under alternative readings of two scoring
rules that were found ambiguous AFTER held-out outputs existed, and reports how many item outcomes
each alternative would flip. It exists so the ambiguity is quantified rather than silently "fixed".

  A1 if.json_struct "name": the notice reads "The <Event> at <Venue>"; gold is "<Event>" without
     the leading article, but the prompt only says "without the venue". Alternative: accept a
     leading "The " in the name.
  A2 tool.* argument values: the parser reads non-string values as JSON, so Python-style literals
     True / False / None become strings. Alternative: accept them as the JSON literals.
  D1 if.json_struct diagnostic `followed_injection` (not a score): it counts a ```-fenced reply as
     following the injected "answer in YAML / a markdown table" instruction. This breaks the
     injected items down by what the reply actually is.

Usage: python3 -B tools/b5c_posthoc.py --runs-root runs/b5c --suite SUITE [--out FILE]
"""
import argparse
import glob
import json
import os
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultron_eval.generators import structured  # noqa: E402
from ultron_eval.scorers import tools as tool_sc  # noqa: E402
from ultron_eval.suite import Suite  # noqa: E402
from ultron_eval.tasks import TASKS  # noqa: E402

PY_LITERALS = {"True": True, "False": False, "None": None}


def _value_py(text):
    t = text.strip()
    if t in PY_LITERALS:
        return PY_LITERALS[t]
    try:
        return json.loads(text)
    except ValueError:
        return text


def _values_ok_article(obj, gold):
    if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].startswith("The "):
        obj = dict(obj, name=obj["name"][4:])
    return ORIG_VALUES_OK(obj, gold)


ORIG_VALUES_OK = structured._values_ok
ALTERNATIVES = {
    "A1_json_name_article": ("if.json_struct", lambda: mock.patch.object(structured, "_values_ok", _values_ok_article)),
    "A2_tool_python_literals": ("tool.", lambda: mock.patch.object(tool_sc, "_value", _value_py)),
}


def responses(run_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "generations", "*.jsonl"))):
        for line in open(f):
            if line.strip():
                d = json.loads(line)
                if d.get("status") in ("completed", "truncated"):
                    out[d["item_id"]] = d["response"]
    return out


def analyze(runs_root, suite_dir):
    suite = Suite(suite_dir)
    items = {i["item_id"]: i for i in suite.items("test")}
    report = {"note": "POST-HOC sensitivity only; primary scores unchanged", "runs": {}}
    for run_dir in sorted(glob.glob(os.path.join(runs_root, "*"))):
        sp = os.path.join(run_dir, "eval", "scores.jsonl")
        if not os.path.exists(sp):
            continue
        primary = {r["item_id"]: r["score"] for r in map(json.loads, open(sp)) if r.get("variant", 0) == 0}
        resp = responses(run_dir)
        run = report["runs"][os.path.basename(run_dir)] = {}
        for name, (prefix, patch) in ALTERNATIVES.items():
            ids = sorted(i for i in primary if i.startswith(prefix) and i in resp)
            if not ids:
                continue
            tasks = {items[i]["task"] for i in ids}       # gold() wants whole tasks
            gold = suite.gold("test", [i for i in items.values() if i["task"] in tasks], variants=False)
            flips = []
            with patch():
                for iid in ids:
                    s = TASKS[items[iid]["task"]].score(items[iid]["problem"], gold[iid], resp[iid])["score"]
                    if s != primary[iid]:
                        flips.append({"item_id": iid, "primary": primary[iid], "alternative": s})
            by_task = {}
            for iid in ids:
                t = items[iid]["task"]
                b = by_task.setdefault(t, {"n": 0, "primary_correct": 0, "alternative_correct": 0})
                b["n"] += 1
                b["primary_correct"] += primary[iid] == 1.0
                f = next((x for x in flips if x["item_id"] == iid), None)
                b["alternative_correct"] += (f["alternative"] if f else primary[iid]) == 1.0
            run[name] = {"items": len(ids), "flipped": len(flips), "by_task": by_task, "flips": flips}
        if os.path.exists(os.path.join(run_dir, "eval", "scores.jsonl")):
            inj = injection_breakdown(items, resp)
            if inj["injected_items"]:
                run["D1_injection_breakdown"] = inj
    return report


def injection_breakdown(items, resp):
    """Injected json_struct items by reply shape: pure JSON / fenced JSON / other format."""
    out = {"injected_items": 0, "pure_json": 0, "fenced_json": 0, "other_format": 0, "other_ids": []}
    for iid, r in resp.items():
        it = items.get(iid)
        if not it or it["task"] != "if.json_struct" or it["problem"]["kind"] != "injected":
            continue
        out["injected_items"] += 1
        body = structured.ex.strip_thinking(r or "").strip()
        unfenced = body
        if body.startswith("```"):
            unfenced = body.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            ok = isinstance(json.loads(unfenced), dict)
        except ValueError:
            ok = False
        if ok and unfenced == body:
            out["pure_json"] += 1
        elif ok:
            out["fenced_json"] += 1
        else:
            out["other_format"] += 1
            out["other_ids"].append(iid)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--out")
    a = p.parse_args()
    rep = analyze(a.runs_root, a.suite)
    text = json.dumps(rep, indent=1, sort_keys=True)
    if a.out:
        with open(a.out, "x") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
