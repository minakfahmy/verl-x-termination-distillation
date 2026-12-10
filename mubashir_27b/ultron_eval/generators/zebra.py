"""Zebra / Einstein grid puzzles with a unique solution.

Procedure: sample a latent solution grid, then add true clues (type sampled by weight) until the
solver finds exactly one solution, then greedily drop clues that are redundant. The result is a
minimal (irreducible) clue set: removing any single clue makes the puzzle ambiguous.

Clue encoding (JSON lists, attribute values are surface strings):
  ["pos", a, v, i]           a=v lives in house i (1-based)
  ["notpos", a, v, i]        a=v does not live in house i
  ["same", a, v, b, w]       a=v and b=w live in the same house
  ["diff", a, v, b, w]       ... in different houses
  ["left", a, v, b, w]       house(a=v) == house(b=w) - 1
  ["before", a, v, b, w]     house(a=v) <  house(b=w)
  ["next", a, v, b, w]       |house(a=v) - house(b=w)| == 1
"""
import itertools
import json

from ..common import rng_for, weighted_choice

GENERATOR_VERSION = "zebra-gen-1"
PROMPT_VERSION = "zebra-prompt-1"

POOLS = {
    "name": ["Aarav", "Beatriz", "Callum", "Dagny", "Emeka", "Farida", "Gideon", "Hana",
             "Ilse", "Jovan", "Kaito", "Leilani", "Matteo", "Nadia", "Oskar", "Priya",
             "Quentin", "Rosalind", "Soren", "Tamsin", "Ulrich", "Vesna", "Wren", "Ximena",
             "Yusuf", "Zelda", "Anouk", "Bram", "Cosima", "Dmitri"],
    "color": ["red", "green", "blue", "yellow", "white", "purple", "orange", "teal",
              "gray", "pink", "black", "maroon"],
    "pet": ["cat", "dog", "parrot", "hamster", "goldfish", "ferret", "rabbit", "tortoise",
            "iguana", "canary", "hedgehog", "chinchilla"],
    "drink": ["tea", "coffee", "milk", "lemonade", "water", "cocoa", "kefir", "cider",
              "kombucha", "horchata", "lassi", "mate"],
    "hobby": ["chess", "pottery", "fencing", "origami", "rowing", "knitting", "archery",
              "juggling", "birdwatching", "calligraphy", "geocaching", "beekeeping"],
    "job": ["baker", "pilot", "nurse", "carpenter", "librarian", "chemist", "tailor",
            "surveyor", "jeweler", "plumber", "botanist", "cartographer"],
    "instrument": ["violin", "cello", "flute", "harp", "oboe", "banjo", "trumpet", "piano",
                   "accordion", "clarinet", "sitar", "ukulele"],
}

# How a person holding value v of each attribute is referred to in a clue.
PHRASES = {
    "name": "{v}",
    "color": "the person who lives in the {v} house",
    "pet": "the person who keeps the {v}",
    "drink": "the person who drinks {v}",
    "hobby": "the person whose hobby is {v}",
    "job": "the {v}",
    "instrument": "the person who plays the {v}",
}

CLUE_WEIGHTS = [("same", 3.0), ("left", 1.5), ("next", 1.5), ("before", 1.0),
                ("diff", 1.0), ("pos", 0.7), ("notpos", 0.7)]
BINARY = ("same", "diff", "left", "before", "next")


# ---------------------------------------------------------------- solver

def _compile(attrs, clues):
    cats = sorted(attrs)
    ci = {c: i for i, c in enumerate(cats)}
    vi = {c: {v: j for j, v in enumerate(attrs[c])} for c in cats}
    out = []
    for cl in clues:
        if cl[0] in ("pos", "notpos"):
            out.append((cl[0], (ci[cl[1]], vi[cl[1]][cl[2]]), cl[3] - 1))
        else:
            out.append((cl[0], (ci[cl[1]], vi[cl[1]][cl[2]]), (ci[cl[3]], vi[cl[3]][cl[4]])))
    return cats, out


def _holds(kind, h1, h2):
    if kind == "same":
        return h1 == h2
    if kind == "diff":
        return h1 != h2
    if kind == "left":
        return h1 == h2 - 1
    if kind == "before":
        return h1 < h2
    if kind == "next":
        return abs(h1 - h2) == 1
    raise ValueError(kind)


def count_solutions(n, attrs, clues, limit=2):
    """Number of solutions, capped at ``limit``. attrs: {category: [values]}.

    Search: one permutation per attribute (perm[value_index] = house), attributes ordered by
    how few permutations survive their unary clues; each binary clue is checked as soon as both
    of its attributes are assigned.
    """
    cats, compiled = _compile(attrs, clues)
    perms = list(itertools.permutations(range(n)))
    cand = []
    for a in range(len(cats)):
        unary = [c for c in compiled if c[0] in ("pos", "notpos") and c[1][0] == a]
        cand.append([p for p in perms if all((p[c[1][1]] == c[2]) == (c[0] == "pos") for c in unary)])
    order = sorted(range(len(cats)), key=lambda a: (len(cand[a]), a))
    rank = {a: r for r, a in enumerate(order)}
    checks = [[] for _ in order]
    for c in compiled:
        if c[0] in BINARY:
            checks[max(rank[c[1][0]], rank[c[2][0]])].append(c)
    pos = [None] * len(cats)
    found = 0

    def rec(r):
        nonlocal found
        if r == len(order):
            found += 1
            return found >= limit
        a = order[r]
        for p in cand[a]:
            pos[a] = p
            if all(_holds(k, pos[x[0]][x[1]], pos[y[0]][y[1]]) for k, x, y in checks[r]):
                if rec(r + 1):
                    return True
        pos[a] = None
        return False

    rec(0)
    return found


# ---------------------------------------------------------------- generation

def _true_clues(n, cats, grid):
    """All true clues for a solution grid (grid[h][cat] = value), bucketed by type, sorted."""
    house = {(c, grid[h][c]): h for h in range(n) for c in cats}
    keys = sorted(house)
    buckets = {k: [] for k, _ in CLUE_WEIGHTS}
    for (c, v) in keys:
        h = house[(c, v)]
        for i in range(n):
            buckets["pos" if i == h else "notpos"].append(["pos" if i == h else "notpos", c, v, i + 1])
    for (c1, v1), (c2, v2) in itertools.permutations(keys, 2):
        if c1 == c2:
            continue
        h1, h2 = house[(c1, v1)], house[(c2, v2)]
        ordered_pair = (c1, v1) < (c2, v2)  # symmetric relations listed once
        if h1 == h2 and ordered_pair:
            buckets["same"].append(["same", c1, v1, c2, v2])
        if h1 != h2 and ordered_pair:
            buckets["diff"].append(["diff", c1, v1, c2, v2])
        if abs(h1 - h2) == 1 and ordered_pair:
            buckets["next"].append(["next", c1, v1, c2, v2])
        if h1 == h2 - 1:
            buckets["left"].append(["left", c1, v1, c2, v2])
        if h1 < h2:
            buckets["before"].append(["before", c1, v1, c2, v2])
    return buckets


def generate(seed_parts, houses, attributes):
    """Return (problem, gold). seed_parts: tuple used to derive the RNG."""
    rng = rng_for(*seed_parts)
    others = sorted(c for c in POOLS if c != "name")
    rng.shuffle(others)
    cats = sorted(["name"] + others[: attributes - 1])
    values = {}
    for c in cats:
        pool = list(POOLS[c])
        rng.shuffle(pool)
        values[c] = pool[:houses]
    grid = [{c: values[c][h] for c in cats} for h in range(houses)]
    attrs = {c: sorted(values[c]) for c in cats}  # displayed alphabetically: no positional leak

    buckets = _true_clues(houses, cats, grid)
    for k in buckets:
        rng.shuffle(buckets[k])
    chosen = []
    while count_solutions(houses, attrs, chosen) != 1:
        live = [(k, w) for k, w in CLUE_WEIGHTS if buckets[k]]
        chosen.append(buckets[weighted_choice(rng, live)].pop())
    # Minimize: drop each clue (random order) if uniqueness survives without it.
    order = list(range(len(chosen)))
    rng.shuffle(order)
    keep = set(order)
    for i in order:
        trial = [chosen[j] for j in sorted(keep - {i})]
        if count_solutions(houses, attrs, trial) == 1:
            keep.discard(i)
    clues = [chosen[j] for j in sorted(keep)]
    rng.shuffle(clues)
    problem = {"houses": houses, "attributes": attrs, "clues": clues}
    gold = {"grid": {str(h + 1): grid[h] for h in range(houses)}}
    return problem, gold


def make_variant(problem, gold, seed_parts):
    """Surface variant: rename every person and reorder the clues. Same logical puzzle."""
    rng = rng_for(*seed_parts)
    old = problem["attributes"]["name"]
    fresh = [x for x in POOLS["name"] if x not in old]
    rng.shuffle(fresh)
    ren = dict(zip(old, fresh[: len(old)]))

    def r(cat, v):
        return ren[v] if cat == "name" else v

    clues = []
    for cl in problem["clues"]:
        if cl[0] in ("pos", "notpos"):
            clues.append([cl[0], cl[1], r(cl[1], cl[2]), cl[3]])
        else:
            clues.append([cl[0], cl[1], r(cl[1], cl[2]), cl[3], r(cl[3], cl[4])])
    rng.shuffle(clues)
    attrs = dict(problem["attributes"], name=sorted(ren.values()))
    new_problem = {"houses": problem["houses"], "attributes": attrs, "clues": clues,
                   "renamed_from": {ren[k]: k for k in sorted(ren)}}
    new_gold = {"grid": {h: {c: r(c, v) for c, v in row.items()} for h, row in gold["grid"].items()}}
    return new_problem, new_gold


# ---------------------------------------------------------------- rendering

def _ref(cat, v):
    return PHRASES[cat].format(v=v)


def _cap(s):
    return s[0].upper() + s[1:]


def render_clue(cl):
    k = cl[0]
    if k == "pos":
        return f"{_cap(_ref(cl[1], cl[2]))} lives in house {cl[3]}."
    if k == "notpos":
        return f"{_cap(_ref(cl[1], cl[2]))} does not live in house {cl[3]}."
    a, b = _ref(cl[1], cl[2]), _ref(cl[3], cl[4])
    return {
        "same": f"{_cap(a)} and {b} live in the same house.",
        "diff": f"{_cap(a)} and {b} live in different houses.",
        "left": f"{_cap(a)} lives directly to the left of {b}.",
        "before": f"{_cap(a)} lives somewhere to the left of {b}.",
        "next": f"{_cap(a)} and {b} live next to each other.",
    }[k]


def render_prompt(problem):
    n, attrs = problem["houses"], problem["attributes"]
    lines = [
        f"Solve this logic puzzle. There are {n} houses in a row, numbered 1 to {n} from left "
        f"to right. Each house is occupied by exactly one person. For each attribute below, every "
        f"person has exactly one of the listed values and no two people share a value.",
        "",
    ]
    lines += [f"- {c}: {', '.join(attrs[c])}" for c in sorted(attrs)]
    lines += ["", "Clues:"]
    lines += [f"{i}. {render_clue(cl)}" for i, cl in enumerate(problem["clues"], 1)]
    row = "{" + ", ".join(f'"{c}": "..."' for c in sorted(attrs)) + "}"
    ex = "{" + f'"1": {row}, "2": {row}, ...' + "}"
    lines += [
        "",
        "The clues have exactly one solution. Work out the complete assignment.",
        "",
        'End your response with a line containing only "FINAL ANSWER:", followed by a single JSON '
        "object that maps every house number (as a string) to an object giving that house's value "
        "for every attribute, using the attribute names and values exactly as listed above:",
        "FINAL ANSWER:",
        ex,
    ]
    return "\n".join(lines)


def gold_response(problem, gold):
    return "FINAL ANSWER:\n" + json.dumps(gold["grid"], sort_keys=True)
