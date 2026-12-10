"""Coding scorers: test-based generation and repair (sandboxed execution) and output prediction.

score(problem, gold, response) -> {score, parse_status, lenient_score, ...diagnostics}.

Generation / repair (HumanEval+, MBPP+ debugging):
  STRICT  the last ```python (or bare ```) block after thinking is the program. It is run with the
          dataset's own test harness (EvalPlus base + extended inputs) in ultron_eval.sandbox.
          The original prompt's import lines are prepended (as EvalPlus's sanitizer does), so a
          solution is not failed for omitting `from typing import List`. Pass iff exit code 0.
  no code block -> parse_error. If the block lacks `def <entry_point>`, it is treated as a body
  continuation of the prompt (also EvalPlus behaviour).
  LENIENT is identical (execution has no lenient variant).
Output prediction (CRUXEval-O):
  STRICT  "FINAL ANSWER:" then a Python literal; ast.literal_eval(answer) == literal_eval(gold).
          Nothing is executed. Non-literal answers -> parse_error.
  LENIENT also accepts `assert f(...) == <literal>` or `f(...) == <literal>` forms.
"""
import ast
import re

from . import extract as ex
from .. import sandbox

BLOCK_RE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.S | re.I)
EXEC_TIMEOUT_S = 60


def last_code_block(response):
    body = ex.strip_thinking(response or "")
    if not body.strip():
        return None, ex.NO_ANSWER
    blocks = BLOCK_RE.findall(body)
    if not blocks:
        return None, ex.PARSE_ERROR
    return blocks[-1], ex.OK


def import_header(prompt):
    return "\n".join(l for l in prompt.splitlines() if re.match(r"\s*(import|from)\s+\S+", l)
                     and not l.startswith((" ", "\t")))


def build_program(problem, code, test):
    entry = problem["entry_point"]
    if re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", code, re.M):
        src = import_header(problem.get("prompt", "")) + "\n\n" + code
    else:
        src = problem.get("prompt", "") + code
    if problem.get("harness") == "script":        # MBPP+: the test calls the function by name
        return f"{src}\n\n{test}\n"
    return f"{src}\n\n{test}\n\ncheck({entry})\n"


def score_exec(problem, gold, response, runner=None):
    code, status = last_code_block(response)
    out = {"score": 0.0, "lenient_score": 0.0, "parse_status": status, "exec_status": None, "error_tail": None}
    if status != ex.OK:
        return out
    program = build_program(problem, code, gold["test"])
    try:
        ast.parse(program)          # the assembled program: a body-only block is valid after the prompt
    except SyntaxError:
        out.update(exec_status="syntax_error")
        return out
    run = runner or sandbox.run_python
    res = run(program, timeout_s=EXEC_TIMEOUT_S, cpu_s=EXEC_TIMEOUT_S)
    ok = res["status"] == "pass"
    tail = res.get("stderr_tail") or ""
    out.update(score=float(ok), lenient_score=float(ok), exec_status=res["status"],
               error_tail=None if ok else tail.strip().splitlines()[-1][:200] if tail.strip() else None)
    return out


NOT_LITERAL = object()


def _literal(text):
    try:
        return ast.literal_eval(text.strip())
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return NOT_LITERAL


def _same(a, b):
    """CRUXEval's own criterion is `assert f(input) == output`, i.e. Python equality."""
    try:
        return bool(a == b)
    except Exception:       # noqa: BLE001 - comparison of exotic values
        return False


def score_crux(problem, gold, response):
    want = _literal(gold["output"])
    ans, status = ex.strict_answer(response)
    got = _literal(ans) if status == ex.OK else NOT_LITERAL
    if status == ex.OK and got is NOT_LITERAL:
        status = ex.PARSE_ERROR
    strict = status == ex.OK and _same(got, want)
    lenient = strict
    if not lenient:
        body = ex.strip_thinking(response or "")
        cands = [m.group(1) for m in re.finditer(r"==\s*(.+)$", body, re.M)]
        if ans is not None:
            cands.append(ans.split("==")[-1])
        for c in cands:
            v = _literal(c.strip().strip("`"))
            if v is not NOT_LITERAL and _same(v, want):
                lenient = True
                break
    return {"score": float(strict), "lenient_score": float(lenient), "parse_status": status}
