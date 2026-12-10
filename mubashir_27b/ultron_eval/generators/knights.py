"""Knights-and-knaves puzzles with a unique solution.

Knights always tell the truth, knaves always lie, so each speaker is a knight iff their statement
is true. Every person makes one statement; statements are resampled until brute force over all
2^n assignments finds exactly one consistent assignment.

Statement encoding (JSON lists; people are referred to by index into ``people``):
  ["is", i, kind]         person i is a <kind> (kind: "knight" | "knave")
  ["and", s, t] / ["or", s, t]   over two "is" atoms
  ["same", i, j]          i and j are the same kind
  ["diff", i, j]          i and j are different kinds
  ["count", kind, k]      exactly k of the people in the puzzle are <kind>
"""
import itertools
import json

from ..common import rng_for, weighted_choice

GENERATOR_VERSION = "knights-gen-1"
PROMPT_VERSION = "knights-prompt-1"

NAMES = ["Ada", "Basil", "Cleo", "Dorian", "Esme", "Felix", "Greta", "Hugo", "Iris", "Jasper",
         "Kira", "Lionel", "Mabel", "Nico", "Opal", "Percy", "Quinn", "Rhea", "Silas", "Thea",
         "Umar", "Vera", "Wade", "Yara", "Zane", "Amos", "Bettina", "Cyrus", "Delphine", "Ezra"]

STATEMENT_WEIGHTS = [("is", 2.0), ("and", 1.5), ("or", 1.5), ("same", 1.0), ("diff", 1.0),
                     ("count", 0.8)]


def evaluate(stmt, assign):
    """assign: tuple of bools (True = knight)."""
    k = stmt[0]
    if k == "is":
        return assign[stmt[1]] == (stmt[2] == "knight")
    if k == "and":
        return evaluate(stmt[1], assign) and evaluate(stmt[2], assign)
    if k == "or":
        return evaluate(stmt[1], assign) or evaluate(stmt[2], assign)
    if k == "same":
        return assign[stmt[1]] == assign[stmt[2]]
    if k == "diff":
        return assign[stmt[1]] != assign[stmt[2]]
    if k == "count":
        want = stmt[1] == "knight"
        return sum(1 for a in assign if a == want) == stmt[2]
    raise ValueError(k)


def solutions(statements):
    n = len(statements)
    return [a for a in itertools.product((True, False), repeat=n)
            if all(a[i] == evaluate(statements[i], a) for i in range(n))]


def _atom(rng, n, speaker):
    others = [j for j in range(n) if j != speaker]
    return ["is", rng.choice(others), rng.choice(["knight", "knave"])]


def _statement(rng, n, speaker):
    kinds = [(k, w) for k, w in STATEMENT_WEIGHTS if n >= 3 or k not in ("and", "or", "same", "diff")]
    k = weighted_choice(rng, kinds)
    others = [j for j in range(n) if j != speaker]
    if k == "is":
        return _atom(rng, n, speaker)
    if k in ("and", "or"):
        a = _atom(rng, n, speaker)
        b = _atom(rng, n, speaker)
        while b[1] == a[1]:
            b = _atom(rng, n, speaker)
        return [k, a, b]
    if k in ("same", "diff"):
        i = rng.choice(others)
        j = rng.choice([x for x in others if x != i])
        return [k, min(i, j), max(i, j)]
    return ["count", rng.choice(["knight", "knave"]), rng.randrange(0, n + 1)]


def generate(seed_parts, people, max_tries=10000):
    rng = rng_for(*seed_parts)
    pool = list(NAMES)
    rng.shuffle(pool)
    names = pool[:people]
    for _ in range(max_tries):
        stmts = [_statement(rng, people, i) for i in range(people)]
        sols = solutions(stmts)
        if len(sols) == 1:
            problem = {"people": names, "statements": stmts}
            gold = {"roles": {names[i]: ("knight" if sols[0][i] else "knave") for i in range(people)}}
            return problem, gold
    raise RuntimeError("no unique puzzle found")


def make_variant(problem, gold, seed_parts):
    """Surface variant: rename everyone and present the speakers in a different order."""
    rng = rng_for(*seed_parts)
    old = problem["people"]
    fresh = [x for x in NAMES if x not in old]
    rng.shuffle(fresh)
    ren = dict(zip(old, fresh[: len(old)]))
    n = len(old)
    perm = list(range(n))
    rng.shuffle(perm)  # new position p holds old person perm[p]
    new_index = {old_i: p for p, old_i in enumerate(perm)}

    def remap(s):
        k = s[0]
        if k == "is":
            return ["is", new_index[s[1]], s[2]]
        if k in ("and", "or"):
            return [k, remap(s[1]), remap(s[2])]
        if k in ("same", "diff"):
            i, j = new_index[s[1]], new_index[s[2]]
            return [k, min(i, j), max(i, j)]
        return list(s)

    problem2 = {"people": [ren[old[i]] for i in perm],
                "statements": [remap(problem["statements"][i]) for i in perm],
                "renamed_from": {ren[k]: k for k in sorted(ren)}}
    gold2 = {"roles": {ren[k]: v for k, v in gold["roles"].items()}}
    return problem2, gold2


def render_statement(s, names, speaker):
    def who(i):
        return "I" if i == speaker else names[i]

    def atom(a):
        art = "a knight" if a[2] == "knight" else "a knave"
        return f"{who(a[1])} {'am' if a[1] == speaker else 'is'} {art}"

    k = s[0]
    if k == "is":
        return atom(s)
    if k == "and":
        return f"{atom(s[1])} and {atom(s[2])}"
    if k == "or":
        return f"{atom(s[1])} or {atom(s[2])} (or both)"
    if k == "same":
        return f"{who(s[1])} and {who(s[2])} are the same kind"
    if k == "diff":
        return f"{who(s[1])} and {who(s[2])} are different kinds"
    kind = "knights" if s[1] == "knight" else "knaves"
    return f"exactly {s[2]} of the {len(names)} of us {'is a ' + s[1] if s[2] == 1 else 'are ' + kind}"


def render_prompt(problem):
    names = problem["people"]
    lines = [
        f"On an island, every inhabitant is either a knight, who always tells the truth, or a "
        f"knave, who always lies. You meet {len(names)} inhabitants: {', '.join(names)}.",
        "",
    ]
    for i, s in enumerate(problem["statements"]):
        text = render_statement(s, names, i)
        lines.append(f'{names[i]} says: "{text[0].upper() + text[1:]}."')
    lines += [
        "",
        "Exactly one assignment of knights and knaves is consistent with these statements. "
        "Determine who is a knight and who is a knave.",
        "",
        'End your response with a line containing only "FINAL ANSWER:", followed by a single JSON '
        'object that maps every inhabitant\'s name to "knight" or "knave":',
        "FINAL ANSWER:",
        "{" + ", ".join(f'"{n}": "..."' for n in names) + "}",
    ]
    return "\n".join(lines)


def gold_response(problem, gold):
    return "FINAL ANSWER:\n" + json.dumps(gold["roles"], sort_keys=True)
