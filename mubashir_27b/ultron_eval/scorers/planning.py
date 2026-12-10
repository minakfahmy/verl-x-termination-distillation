"""Blocksworld plan validation with a STRIPS simulator (independent of the generator's BFS).

score = 1.0 iff every action's preconditions hold when it is applied AND the goal facts hold
after the last action. Any valid plan is accepted, not only the reference plan. Optimality
(length == BFS optimum) is reported separately and never folded into the score.
"""
import re

from . import extract as ex

ACTION_RE = re.compile(r"(pickup|putdown|unstack|stack)\(\s*([A-Za-z])\s*(?:,\s*([A-Za-z])\s*)?\)", re.I)
ARITY = {"pickup": 1, "putdown": 1, "unstack": 2, "stack": 2}


def initial_facts(state):
    facts = set()
    for t in state["towers"]:
        facts.add(("ontable", t[0]))
        facts.update(("on", t[i], t[i - 1]) for i in range(1, len(t)))
        facts.add(("clear", t[-1]))
    facts.add(("holding", state["holding"]) if state["holding"] else ("handempty",))
    return facts


def operator(name, args):
    """(preconditions, delete list, add list) for a ground action."""
    if name == "pickup":
        (x,) = args
        pre = {("ontable", x), ("clear", x), ("handempty",)}
        return pre, pre, {("holding", x)}
    if name == "putdown":
        (x,) = args
        pre = {("holding", x)}
        return pre, pre, {("ontable", x), ("clear", x), ("handempty",)}
    if name == "unstack":
        x, y = args
        pre = {("on", x, y), ("clear", x), ("handempty",)}
        return pre, pre, {("holding", x), ("clear", y)}
    if name == "stack":
        x, y = args
        pre = {("holding", x), ("clear", y)}
        return pre, pre, {("on", x, y), ("clear", x), ("handempty",)}
    raise ValueError(name)


def simulate(state, plan, blocks):
    """Run plan (list of (name, args)). Returns (final_facts, first_failure_index or None)."""
    facts = initial_facts(state)
    for i, (name, args) in enumerate(plan):
        if any(a not in blocks for a in args) or len(set(args)) != len(args):
            return facts, i
        pre, dele, add = operator(name, args)
        if not pre <= facts:
            return facts, i
        facts = (facts - dele) | add
    return facts, None


def _parse_line(line):
    m = ACTION_RE.fullmatch(line.strip())
    if not m:
        return None
    name = m.group(1).lower()
    args = tuple(a.upper() for a in (m.group(2), m.group(3)) if a)
    return (name, args) if len(args) == ARITY[name] else None


def parse_strict(response):
    ans, status = ex.strict_answer(response)
    if status != ex.OK:
        return None, status
    lines = [l for l in ans.splitlines() if l.strip()]
    plan = [_parse_line(l) for l in lines]
    if not plan or any(p is None for p in plan):
        return None, ex.PARSE_ERROR
    return plan, ex.OK


def parse_lenient(response):
    body = ex.strip_thinking(response or "")
    if not body.strip():
        return None, ex.NO_ANSWER
    region = ex.after_marker(body)
    region = body if region is None else region
    plan = []
    for m in ACTION_RE.finditer(region):
        p = _parse_line(m.group(0))
        if p:
            plan.append(p)
    return (plan, ex.OK) if plan else (None, ex.PARSE_ERROR)


def _fmt(plan):
    return [f"{n}({','.join(a)})" for n, a in plan]


def _metrics(plan, problem, gold):
    start = problem.get("current", problem["init"])
    facts, fail = simulate(start, plan, set(problem["blocks"]))
    reached = fail is None and all(("on", a, b) in facts for a, b in problem["goal"])
    m = {"score": float(reached), "goal_reached": reached, "first_failure": fail,
         "plan_length": len(plan), "optimal_length": gold["optimal_length"],
         "optimal": reached and len(plan) == gold["optimal_length"]}
    if "stale_suffix" in problem:
        m["stale_replay"] = _fmt(plan) == problem["stale_suffix"]
    return m


def score_blocksworld(problem, gold, response):
    zero = {"score": 0.0, "goal_reached": False, "first_failure": None, "plan_length": 0,
            "optimal_length": gold["optimal_length"], "optimal": False}
    plan, status = parse_strict(response)
    out = dict(_metrics(plan, problem, gold) if plan else zero, parse_status=status)
    lplan, lstatus = parse_lenient(response)
    lm = _metrics(lplan, problem, gold) if lplan else zero
    out.update({"lenient_score": lm["score"], "lenient_optimal": lm["optimal"],
                "lenient_parse_status": lstatus})
    return out
