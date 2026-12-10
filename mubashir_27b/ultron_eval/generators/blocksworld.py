"""Blocksworld planning (PlanBench-style 4-operator domain) and a recovery-planning variant.

State representation here: sorted tuple of towers (each bottom->top tuple of block letters) plus
the held block (or None). Optimal plan lengths come from breadth-first search over this
representation. The scorer validates plans with an independent STRIPS fact-set simulator.

Goal: the set of on(X, Y) facts of a random target arrangement (PlanBench convention, partial goal:
blocks not mentioned may be anywhere).

Recovery task: an optimal plan is executed up to a ``stack`` action, which fails: the held block
falls onto the table. The prompt shows the executed history, the failure and the resulting state;
the model must plan from that state to the original goal.
"""
from collections import deque

from ..common import rng_for

GENERATOR_VERSION = "blocksworld-gen-1"
PROMPT_VERSION = "blocksworld-prompt-1"

LETTERS = "ABCDEFGHIJ"


def canon(towers, held=None):
    return (tuple(sorted(tuple(t) for t in towers if t)), held)


def successors(state):
    towers, held = state
    out = []
    if held is None:
        for i, t in enumerate(towers):
            top = t[-1]
            rest = [list(x) for x in towers]
            rest[i] = rest[i][:-1]
            act = f"pickup({top})" if len(t) == 1 else f"unstack({top},{t[-2]})"
            out.append((act, canon(rest, top)))
    else:
        out.append((f"putdown({held})", canon(list(towers) + [(held,)])))
        for i, t in enumerate(towers):
            new = [list(x) for x in towers]
            new[i] = new[i] + [held]
            out.append((f"stack({held},{t[-1]})", canon(new)))
    return out


def on_facts(state):
    return sorted([t[i], t[i - 1]] for t in state[0] for i in range(1, len(t)))


def goal_met(state, goal):
    facts = {tuple(f) for f in on_facts(state)}
    return all(tuple(g) in facts for g in goal)


def bfs_plan(start, goal):
    """Shortest plan (list of action strings) from start to any state satisfying goal."""
    if goal_met(start, goal):
        return []
    parent = {start: None}
    q = deque([start])
    while q:
        s = q.popleft()
        for act, nxt in successors(s):
            if nxt in parent:
                continue
            parent[nxt] = (s, act)
            if goal_met(nxt, goal):
                plan = []
                while parent[nxt] is not None:
                    nxt, a = parent[nxt]
                    plan.append(a)
                return plan[::-1]
            q.append(nxt)
    raise RuntimeError("goal unreachable")


def apply(state, act):
    for a, nxt in successors(state):
        if a == act:
            return nxt
    raise ValueError(f"inapplicable {act}")


def random_state(rng, blocks):
    order = list(blocks)
    rng.shuffle(order)
    towers, cur = [], []
    for b in order:
        if cur and rng.random() < 0.5:
            towers.append(cur)
            cur = []
        cur.append(b)
    towers.append(cur)
    return canon(towers)


def state_json(state):
    return {"towers": [list(t) for t in state[0]], "holding": state[1]}


def generate(seed_parts, blocks, min_plan=None):
    """Return (problem, gold). min_plan defaults to the block count (filters trivial goals)."""
    rng = rng_for(*seed_parts)
    names = list(LETTERS[:blocks])
    min_plan = blocks if min_plan is None else min_plan
    for _ in range(10000):
        init = random_state(rng, names)
        goal = on_facts(random_state(rng, names))
        if not goal:
            continue
        plan = bfs_plan(init, goal)
        if len(plan) >= min_plan:
            problem = {"blocks": names, "init": state_json(init), "goal": goal}
            return problem, {"optimal_length": len(plan), "reference_plan": plan}
    raise RuntimeError("no instance found")


def generate_recovery(seed_parts, blocks):
    rng = rng_for(*seed_parts)
    for attempt in range(10000):
        base, base_gold = generate(tuple(seed_parts) + ("base", attempt), blocks)
        plan = base_gold["reference_plan"]
        # Failure points: stack actions with at least one action left afterwards in the plan.
        cands = [k for k, a in enumerate(plan) if a.startswith("stack(") and k < len(plan) - 1]
        if not cands:
            continue
        k = rng.choice(cands)
        state = canon(base["init"]["towers"], base["init"]["holding"])
        for a in plan[:k]:
            state = apply(state, a)
        held = state[1]
        failed = canon(list(state[0]) + [(held,)])  # the held block falls onto the table
        replan = bfs_plan(failed, base["goal"])
        if not replan:
            continue
        problem = {"blocks": base["blocks"], "init": base["init"], "goal": base["goal"],
                   "executed": plan[:k], "failed_action": plan[k],
                   "current": state_json(failed), "stale_suffix": plan[k:]}
        return problem, {"optimal_length": len(replan), "reference_plan": replan}
    raise RuntimeError("no recovery instance found")


# ---------------------------------------------------------------- rendering

def describe_state(st):
    parts = []
    for t in st["towers"]:
        parts.append(f"{t[0]} is on the table")
        for i in range(1, len(t)):
            parts.append(f"{t[i]} is on {t[i - 1]}")
    clear = sorted(t[-1] for t in st["towers"])
    s = "; ".join(parts) + ". "
    s += f"Clear blocks (nothing on top): {', '.join(clear)}. "
    s += f"The hand is holding {st['holding']}." if st["holding"] else "The hand is empty."
    return s


def describe_goal(goal):
    return "; ".join(f"{a} is on {b}" for a, b in goal) + "."


RULES = """You are controlling a robot hand that rearranges lettered blocks on a table. The available actions are:
- pickup(X): pick up block X from the table. Requires: the hand is empty, X is on the table, and X is clear.
- putdown(X): put the held block X down on the table. Requires: the hand is holding X.
- unstack(X,Y): pick up block X from on top of block Y. Requires: the hand is empty, X is on Y, and X is clear.
- stack(X,Y): put the held block X on top of block Y. Requires: the hand is holding X and Y is clear.
A block is clear if no block is on top of it and it is not being held. The hand holds at most one block."""

OUTPUT = """End your response with a line containing only "FINAL ANSWER:", followed by the plan with exactly one action per line, written exactly in the action syntax above and with nothing else on those lines, for example:
FINAL ANSWER:
unstack(B,A)
putdown(B)"""


def render_prompt(problem):
    lines = [RULES, ""]
    if "current" in problem:
        lines += [
            f"Initial state: {describe_state(problem['init'])}",
            f"Goal: {describe_goal(problem['goal'])} (Other blocks may be anywhere.)",
            "",
            "You made a plan and these actions were executed successfully, in order: "
            + (", ".join(problem["executed"]) if problem["executed"] else "(none)") + ".",
            f"Then the action {problem['failed_action']} failed: the block slipped from the hand "
            f"and fell onto the table.",
            f"Current state: {describe_state(problem['current'])}",
            "",
            "Write a new plan that reaches the goal from the current state.",
        ]
    else:
        lines += [
            f"Initial state: {describe_state(problem['init'])}",
            f"Goal: {describe_goal(problem['goal'])} (Other blocks may be anywhere.)",
            "",
            "Write a plan that reaches the goal from the initial state.",
        ]
    lines += ["", OUTPUT]
    return "\n".join(lines)


def gold_response(problem, gold):
    return "FINAL ANSWER:\n" + "\n".join(gold["reference_plan"])
