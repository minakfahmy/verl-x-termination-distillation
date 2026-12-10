"""Single-bug injection into MBPP+ reference solutions (code.debug_mbpp).

Mutation operators (one applied per item, chosen by the seeded rng among the eligible AST nodes):
  compare   < <-> <=, > <-> >=, == <-> !=
  arith     + <-> -
  const     integer literal n -> n + 1 (n in 0..9)
  boolop    and <-> or
  bool      True <-> False
An item is kept only if the reference passes the MBPP+ tests and the mutant FAILS them (both run
in ultron_eval.sandbox at build time), so every item has a real, test-detectable bug. Candidates
are tried in rng order; ast.unparse renders the mutant (comments are dropped for every item alike).
"""
import ast

from ..common import rng_for

GENERATOR_VERSION = "codebug-gen-1"
PROMPT_VERSION = "codebug-prompt-1"

CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def candidates(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for k, op in enumerate(node.ops):
                if type(op) in CMP:
                    out.append(("compare", node, k))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            out.append(("arith", node, None))
        elif isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 9:
            out.append(("const", node, None))
        elif isinstance(node, ast.BoolOp):
            out.append(("boolop", node, None))
        elif isinstance(node, ast.Constant) and type(node.value) is bool:
            out.append(("bool", node, None))
    return out


def apply(code, index):
    tree = ast.parse(code)
    kind, node, k = candidates(tree)[index]
    if kind == "compare":
        node.ops[k] = CMP[type(node.ops[k])]()
    elif kind == "arith":
        node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
    elif kind == "const":
        node.value = node.value + 1
    elif kind == "boolop":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    else:
        node.value = not node.value
    return ast.unparse(tree), kind


def mutate(seed_parts, code, fails_tests):
    """First rng-ordered mutation whose mutant fails the tests. Returns (mutant, kind) or None."""
    n = len(candidates(ast.parse(code)))
    order = list(range(n))
    rng_for(*seed_parts, "mutation").shuffle(order)
    for idx in order[:12]:
        mutant, kind = apply(code, idx)
        if mutant != ast.unparse(ast.parse(code)) and fails_tests(mutant):
            return mutant, kind
    return None


def render(problem):
    return (
        f"The following Python code is meant to solve this task:\n\n{problem['description']}\n\n"
        f"```python\n{problem['buggy_code']}\n```\n\n"
        "The code contains exactly one bug. Find it and fix it. Write the complete corrected code "
        f"(including the function `{problem['entry_point']}` and any imports it needs) in a single "
        "```python code block. Do not include tests or example usage.")


def gold_response(problem, gold):
    return f"Fixed.\n```python\n{gold['reference_code']}\n```"

