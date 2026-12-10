"""Deterministic scorers for the logic tasks (zebra grids, knights and knaves).

Each scorer is a pure function score(problem, gold, response) -> dict with:
  score                 1.0 iff the strict answer equals the unique gold solution
  parse_status          extract.* status of the strict parse
  partial               zebra: fraction of grid cells correct; knights: fraction of people correct
  constraints_ok        fraction of clues/statements the proposed answer satisfies (diagnostic)
  lenient_*             the same metrics under lenient extraction (diagnostic only)

The constraint evaluators below are written independently of the generators' solvers, so the
tests can cross-check gold solutions without trusting generator code.
"""
import re

from . import extract as ex


def _norm(s):
    return " ".join(str(s).split()).lower()


# ---------------------------------------------------------------- zebra

def zebra_clue_holds(clue, grid):
    """grid: {house_int: {category: value}} (values normalized). Independent clue semantics."""
    def houses(cat, val):
        return [h for h, row in grid.items() if row.get(cat) == _norm(val)]

    k = clue[0]
    if k in ("pos", "notpos"):
        hs = houses(clue[1], clue[2])
        return (hs == [clue[3]]) if k == "pos" else (len(hs) == 1 and hs[0] != clue[3])
    a, b = houses(clue[1], clue[2]), houses(clue[3], clue[4])
    if len(a) != 1 or len(b) != 1:
        return False
    x, y = a[0], b[0]
    return {"same": x == y, "diff": x != y, "left": x + 1 == y, "before": x < y,
            "next": abs(x - y) == 1}[k]


def _zebra_grid(obj, problem, strict):
    """Normalize a proposed grid to {house_int: {cat: value}}; None if the schema is wrong."""
    n, cats = problem["houses"], sorted(problem["attributes"])
    if not isinstance(obj, dict):
        return None
    grid = {}
    for key, row in obj.items():
        if strict:
            if not (isinstance(key, str) and key.isdigit()):
                return None
            h = int(key)
        else:
            digits = re.findall(r"\d+", str(key))
            if len(digits) != 1:
                continue
            h = int(digits[0])
        if not isinstance(row, dict) or h in grid:
            return None
        r = {_norm(c): _norm(v) for c, v in row.items() if isinstance(v, (str, int))}
        if strict and set(r) != set(cats):
            return None
        grid[h] = r
    if strict and set(grid) != set(range(1, n + 1)):
        return None
    return grid


def _zebra_metrics(grid, problem, gold):
    n, cats = problem["houses"], sorted(problem["attributes"])
    truth = {int(h): {c: _norm(v) for c, v in row.items()} for h, row in gold["grid"].items()}
    cells = sum(1 for h in range(1, n + 1) for c in cats
                if grid.get(h, {}).get(c) == truth[h][c])
    sat = sum(1 for cl in problem["clues"] if zebra_clue_holds(cl, grid))
    return {"score": float(cells == n * len(cats)), "partial": cells / (n * len(cats)),
            "constraints_ok": sat / len(problem["clues"])}


def score_zebra(problem, gold, response):
    zero = {"score": 0.0, "partial": 0.0, "constraints_ok": 0.0}
    obj, status = ex.strict_json(response)
    grid = _zebra_grid(obj, problem, strict=True) if status == ex.OK else None
    if status == ex.OK and grid is None:
        status = ex.SCHEMA_ERROR
    out = dict(_zebra_metrics(grid, problem, gold) if grid is not None else zero, parse_status=status)
    lobj, lstatus = ex.lenient_json(response)
    lgrid = _zebra_grid(lobj, problem, strict=False) if lstatus == ex.OK else None
    if lstatus == ex.OK and lgrid is None:
        lstatus = ex.SCHEMA_ERROR
    lm = _zebra_metrics(lgrid, problem, gold) if lgrid is not None else zero
    out.update({f"lenient_{k}": v for k, v in lm.items()}, lenient_parse_status=lstatus)
    return out


# ---------------------------------------------------------------- knights and knaves

def knights_statement_true(stmt, roles):
    """roles: list of 'knight'/'knave' indexed like problem['people']. Independent semantics."""
    k = stmt[0]
    if k == "is":
        return roles[stmt[1]] == stmt[2]
    if k == "and":
        return knights_statement_true(stmt[1], roles) and knights_statement_true(stmt[2], roles)
    if k == "or":
        return knights_statement_true(stmt[1], roles) or knights_statement_true(stmt[2], roles)
    if k == "same":
        return roles[stmt[1]] == roles[stmt[2]]
    if k == "diff":
        return roles[stmt[1]] != roles[stmt[2]]
    if k == "count":
        return roles.count(stmt[1]) == stmt[2]
    raise ValueError(k)


def knights_consistent(problem, roles):
    """Fraction of speakers whose role agrees with the truth of their statement."""
    ok = sum(1 for i, s in enumerate(problem["statements"])
             if (roles[i] == "knight") == knights_statement_true(s, roles))
    return ok / len(problem["statements"])


def _knights_roles(obj, problem, strict):
    names = problem["people"]
    if not isinstance(obj, dict):
        return None
    if strict:
        if set(obj) != set(names) or not all(isinstance(v, str) for v in obj.values()):
            return None
        roles = [_norm(obj[n]) for n in names]
        return roles if all(r in ("knight", "knave") for r in roles) else None
    by = {_norm(k): _norm(v) for k, v in obj.items() if isinstance(v, str)}
    roles = []
    for n in names:
        r = by.get(_norm(n), "")
        roles.append("knave" if "knave" in r else "knight" if "knight" in r else "?")
    return roles


def _knights_metrics(roles, problem, gold):
    truth = [gold["roles"][n] for n in problem["people"]]
    correct = sum(1 for a, b in zip(roles, truth) if a == b)
    cons = knights_consistent(problem, roles) if all(r in ("knight", "knave") for r in roles) else 0.0
    return {"score": float(correct == len(truth)), "partial": correct / len(truth),
            "constraints_ok": cons}


def score_knights(problem, gold, response):
    zero = {"score": 0.0, "partial": 0.0, "constraints_ok": 0.0}
    obj, status = ex.strict_json(response)
    roles = _knights_roles(obj, problem, strict=True) if status == ex.OK else None
    if status == ex.OK and roles is None:
        status = ex.SCHEMA_ERROR
    out = dict(_knights_metrics(roles, problem, gold) if roles else zero, parse_status=status)
    lobj, lstatus = ex.lenient_json(response)
    lroles = _knights_roles(lobj, problem, strict=False) if lstatus == ex.OK else None
    lm = _knights_metrics(lroles, problem, gold) if lroles else zero
    out.update({f"lenient_{k}": v for k, v in lm.items()}, lenient_parse_status=lstatus)
    return out
