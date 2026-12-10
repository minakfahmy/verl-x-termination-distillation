"""B5C task definitions (coding, grounding, tool use, instruction following), registered into
tasks.TASKS. Every task has a single level (L0); subtypes ("kind") alternate by item index so that
any prefix of the hash-ordered item list is balanced across them.

generate(seed_parts, **params): params = {"dev": n_dev}. Static tasks pick records by position in a
seeded hash order (generators/static.py); generated tasks derive everything from seed_parts.
"""
import json

from .generators import codebug, grounding, static, structured
from .scorers import code as code_sc
from .scorers import grounding as gr_sc
from .scorers import ifeval as if_sc
from .scorers import tools as tool_sc

_VALID = {}


def _pick_valid(seed_parts, dev, task, pool, rid, valid):
    """The position-th record of the hash order among records for which valid(record) holds
    (validity is evaluated lazily, in order, and cached), so dev/test stay disjoint."""
    order = static.ordered(seed_parts[0], task, pool, rid)
    want = static.position(seed_parts, dev)
    seen = 0
    for r in order:
        key = (task, rid(r))
        if key not in _VALID:
            _VALID[key] = valid(r)
        if _VALID[key]:
            if seen == want:
                return r, _VALID[key]
            seen += 1
    raise static.SourceError(f"{task}: not enough valid records")


def _passes(program):
    from . import sandbox
    return sandbox.run_python(program, timeout_s=120, cpu_s=120)["status"] == "pass"


# ---------------------------------------------------------------- coding

def gen_humaneval(seed_parts, dev):
    def valid(r):
        prob = {"prompt": r["prompt"], "entry_point": r["entry_point"]}
        return _passes(code_sc.build_program(prob, r["prompt"] + r["canonical_solution"], r["test"]))
    r, _ = _pick_valid(seed_parts, dev, "code.humaneval_plus", static.humaneval_pool(), lambda x: x["task_id"], valid)
    return ({"task_id": r["task_id"], "prompt": r["prompt"], "entry_point": r["entry_point"]},
            {"test": r["test"], "reference_code": r["prompt"] + r["canonical_solution"]})


def render_humaneval(p):
    return ("Complete the following Python function. Write the complete function (including its signature "
            "and any imports it needs) in a single ```python code block. Do not include tests or example usage."
            f"\n\n```python\n{p['prompt']}```")


def gold_humaneval(p, g):
    return f"```python\n{g['reference_code']}\n```"


def gen_debug(seed_parts, dev):
    def valid(r):
        prob = {"prompt": "", "entry_point": r["entry_point"], "harness": "script"}
        if not _passes(code_sc.build_program(prob, r["code"], r["test"])):
            return None
        mut = codebug.mutate(seed_parts[:2] + (r["task_id"],), r["code"],
                             lambda m: not _passes(code_sc.build_program(prob, m, r["test"])))
        return mut
    r, (mutant, kind) = _pick_valid(seed_parts, dev, "code.debug_mbpp", static.mbpp_pool(),
                                    lambda x: str(x["task_id"]), valid)
    header = code_sc.import_header(r["code"])
    return ({"task_id": r["task_id"], "description": r["prompt"], "buggy_code": mutant,
             "entry_point": r["entry_point"], "prompt": header, "harness": "script", "mutation": kind},
            {"test": r["test"], "reference_code": r["code"]})


def gen_crux(seed_parts, dev):
    r = static.pick(seed_parts, dev, "code.cruxeval_o", static.crux_pool(), lambda x: x["id"])
    return {"id": r["id"], "code": r["code"], "input": r["input"]}, {"output": r["output"]}


def render_crux(p):
    return ("Here is a Python function and a call to it.\n\n"
            f"```python\n{p['code']}\n```\n\nCall: f({p['input']})\n\n"
            "Predict the exact value this call returns. Reason step by step if you need to, then end your "
            'response with a line containing only "FINAL ANSWER:", followed by the returned value written as '
            "a Python literal (for example 'abc', [1, 2], {'a': 1}, True).")


def gold_crux(p, g):
    return f"FINAL ANSWER:\n{g['output']}"


# ---------------------------------------------------------------- grounding

def gen_squad(seed_parts, dev):
    ans, un = static.squad_pools()
    i = static.position(seed_parts, dev)
    pool, kind = (ans, "answerable") if i % 2 == 0 else (un, "unanswerable")
    sub = (seed_parts[0], seed_parts[1], "dev", 0, i // 2, 0)     # position i // 2 in its own pool
    r = static.pick(sub, 0, f"ground.squad2.{kind}", pool, lambda x: x["id"])
    return ({"id": r["id"], "title": r["title"], "context": r["context"], "question": r["question"], "kind": kind},
            {"answers": r["gold_answers"]})


# ---------------------------------------------------------------- tool use

def gen_bfcl(cat):
    def gen(seed_parts, dev):
        prob, gold = static.pick(seed_parts, dev, f"tool.bfcl_{cat}", static.bfcl_pool(cat), lambda x: x[0]["id"])
        return prob, gold
    return gen


# ---------------------------------------------------------------- instruction following

def gen_ifeval(seed_parts, dev):
    r = static.pick(seed_parts, dev, "if.ifeval", static.ifeval_pool(), lambda x: str(x["key"]))
    return ({"key": r["key"], "prompt": r["prompt"]},
            {"instruction_id_list": r["ids"], "kwargs": r["kws"]})


# ---------------------------------------------------------------- gold-format checks (suite.py)

def _gold_ok(task):
    def ok(problem, gold):
        if not isinstance(gold, dict):
            return False
        if task in ("code.humaneval_plus", "code.debug_mbpp"):
            return isinstance(gold.get("test"), str) and isinstance(gold.get("reference_code"), str)
        if task == "code.cruxeval_o":
            return code_sc._literal(gold.get("output", "")) is not code_sc.NOT_LITERAL
        if task == "ground.qa":
            return gold.get("status") in gr_sc.QA_STATUS and isinstance(gold.get("citations"), list)
        if task == "ground.claim":
            return gold.get("label") in gr_sc.LABELS and isinstance(gold.get("citations"), list)
        if task == "ground.squad2":
            return isinstance(gold.get("answers"), list)
        if task.startswith("tool."):
            return isinstance(gold.get("ground_truth"), list)
        if task == "if.ifeval":
            return isinstance(gold.get("instruction_id_list"), list) and len(gold["instruction_id_list"]) == len(gold["kwargs"])
        if task == "if.json_struct":
            return set(gold) == set(structured.KEYS)
        return False
    return ok


def _wrap(fn):
    """generate(seed_parts, **params) adapter for the suite builder."""
    def gen(seed_parts, dev):
        return fn(tuple(seed_parts), dev)
    return gen


def register(TASKS, Task):
    def T(name, fam, sub, gen, render, gold, score, version, prompt_version, tools=None):
        TASKS[name] = Task(fam, sub, _wrap(gen), render, gold, score,
                           lambda p, n=name: json.dumps(p, sort_keys=True)[:4000],
                           version, prompt_version, None, tools, _gold_ok(name))
    T("code.humaneval_plus", "B_coding", "python_generation", gen_humaneval, render_humaneval,
      gold_humaneval, code_sc.score_exec, static.GENERATOR_VERSION, "humaneval-prompt-1")
    T("code.debug_mbpp", "B_coding", "debugging", gen_debug, codebug.render, codebug.gold_response,
      code_sc.score_exec, codebug.GENERATOR_VERSION, codebug.PROMPT_VERSION)
    T("code.cruxeval_o", "B_coding", "code_comprehension", gen_crux, render_crux, gold_crux,
      code_sc.score_crux, static.GENERATOR_VERSION, "crux-prompt-1")
    T("ground.qa", "D_grounding", "evidence_qa", lambda s, d: grounding.generate_qa(s), grounding.render_qa,
      grounding.gold_response_qa, gr_sc.score_qa, grounding.GENERATOR_VERSION, grounding.PROMPT_VERSION)
    T("ground.claim", "D_grounding", "claim_verification", lambda s, d: grounding.generate_claim(s),
      grounding.render_claim, grounding.gold_response_claim, gr_sc.score_claim, grounding.GENERATOR_VERSION,
      grounding.PROMPT_VERSION)
    T("ground.squad2", "D_grounding", "abstention_anchor", gen_squad, gr_sc.render_squad,
      gr_sc.gold_response_squad, gr_sc.score_squad, static.GENERATOR_VERSION, "squad-prompt-1")
    for cat, sub in (("simple", "single_call"), ("multiple", "tool_selection"), ("parallel", "multi_call"),
                     ("irrelevance", "no_tool_needed")):
        T(f"tool.bfcl_{cat}", "E_tool_use", sub, gen_bfcl(cat), tool_sc.render_tool, tool_sc.gold_response_tool,
          tool_sc.score_tool, static.GENERATOR_VERSION, "tool-native-1", tools=tool_sc.tools_for)
    T("if.ifeval", "F_instruction", "multi_constraint", gen_ifeval, lambda p: p["prompt"], None,
      if_sc.score_ifeval, static.GENERATOR_VERSION, "ifeval-verbatim-1")
    T("if.json_struct", "F_instruction", "structured_output", lambda s, d: structured.generate(s),
      structured.render, structured.gold_response, structured.score, structured.GENERATOR_VERSION,
      structured.PROMPT_VERSION)
