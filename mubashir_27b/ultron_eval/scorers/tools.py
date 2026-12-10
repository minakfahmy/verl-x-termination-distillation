"""Tool-use scorer for BFCL v3 items answered in the model's NATIVE tool-call format.

The chat template (sha256 c3cf9e34…) renders the tool list into the system turn and asks for
    <tool_call>\\n<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>\\n...</function>\\n</tool_call>
Values that are not strings are written as JSON (template: `args_value | tojson`), so a value is
parsed with json.loads and kept as a string if that fails, the inverse of the template.

Matching follows BFCL's AST checker (possible_answer lists the acceptable values of every
parameter; "" in the list means the parameter may be omitted):
  - function name exact; every parameter used must exist in the schema; required ones present;
  - strings compared after BFCL-style normalization (lowercase; spaces and ,./-_*^ removed);
  - int/float compared numerically (an int is accepted for a float parameter, as in BFCL);
  - lists element-wise in order; dicts recursively against their own allowed-value lists.
Categories: simple/multiple: exactly one call that matches; parallel: exactly as many calls as
expected, matched one-to-one in any order; irrelevance: correct iff no call is made.
Not leaderboard-comparable: native format instead of BFCL's prompt format, and this is an
independent re-implementation of the checker (documented deviation).
"""
import json
import re

from . import extract as ex

CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def to_json_schema(p):
    """BFCL parameter schema -> JSON Schema types the template's tool list can show."""
    if isinstance(p, dict):
        out = {k: to_json_schema(v) for k, v in p.items()}
        if isinstance(p.get("type"), str):
            out["type"] = TYPE_MAP.get(p["type"], p["type"])
        return out
    if isinstance(p, list):
        return [to_json_schema(x) for x in p]
    return p


def tools_for(problem):
    return [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                              "parameters": to_json_schema(f["parameters"])}}
            for f in problem["functions"]]


def _value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def parse_calls(response):
    """(calls, status). calls: list of (name, {param: value})."""
    body = ex.strip_thinking(response or "")
    if not body.strip():
        return [], ex.NO_ANSWER
    calls = [(m.group(1).strip(), {k.strip(): v for k, v in PARAM_RE.findall(m.group(2))})
             for m in CALL_RE.finditer(body)]          # raw text; typed against the schema later
    if not calls and "<tool_call>" in body:
        return [], ex.PARSE_ERROR           # started a call but never formed a valid one
    return calls, ex.OK


def _norm_str(s):
    return re.sub(r"[ ,./\-_*^]", "", s).lower()


def value_ok(got, allowed):
    """allowed: list of acceptable values (BFCL possible_answer entry)."""
    return any(_one_ok(got, a) for a in allowed if a != "")


def _one_ok(got, want):
    if isinstance(want, bool) or isinstance(got, bool):
        return isinstance(got, bool) and isinstance(want, bool) and got == want
    if isinstance(want, (int, float)):
        return isinstance(got, (int, float)) and float(got) == float(want)
    if isinstance(want, str):
        return isinstance(got, str) and _norm_str(got) == _norm_str(want)
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(_one_ok(g, w) for g, w in zip(got, want))
    if isinstance(want, dict):       # nested: each key maps to a list of allowed values
        if not isinstance(got, dict):
            return False
        for k, allowed in want.items():
            if k not in got:
                if "" not in allowed:
                    return False
            elif not value_ok(got[k], allowed):
                return False
        return set(got) <= set(want)
    return got == want


def typed(raw, prop):
    """The template writes strings raw and everything else as JSON: invert using the schema."""
    if (prop or {}).get("type") == "string":
        return raw
    return _value(raw)


def call_ok(call, expected, schema_by_name):
    """expected: {fname: {param: allowed list}}. Returns (ok, reason)."""
    name, raw = call
    (fname, params), = expected.items()
    if name != fname:
        return False, "wrong_function"
    schema = schema_by_name.get(name, {}).get("parameters", {})
    props, required = schema.get("properties", {}), schema.get("required", [])
    args = {k: typed(v, props.get(k)) for k, v in raw.items()}
    if any(a not in props for a in args):
        return False, "unknown_parameter"
    if any(r not in args for r in required):
        return False, "missing_required"
    for p, allowed in params.items():
        if p not in args:
            if "" not in allowed:
                return False, "missing_parameter"
        elif not value_ok(args[p], allowed):
            return False, "wrong_value"
    if any(a not in params for a in args):
        return False, "unexpected_parameter"
    return True, None


def _matching(calls, expected, schemas):
    """One-to-one assignment of calls to expected calls (backtracking; n is small)."""
    if len(calls) != len(expected):
        return False
    used = [False] * len(calls)

    def rec(i):
        if i == len(expected):
            return True
        for j, c in enumerate(calls):
            if not used[j] and call_ok(c, expected[i], schemas)[0]:
                used[j] = True
                if rec(i + 1):
                    return True
                used[j] = False
        return False
    return rec(0)


def score_tool(problem, gold, response):
    calls, status = parse_calls(response)
    names = {f["name"] for f in problem["functions"]}
    out = {"score": 0.0, "lenient_score": 0.0, "parse_status": status, "n_calls": len(calls),
           "hallucinated_function": any(c[0] not in names for c in calls), "reason": None}
    if status != ex.OK:
        return out
    cat = problem["category"]
    if cat == "irrelevance":
        ok = not calls
        out.update(score=float(ok), lenient_score=float(ok), reason=None if ok else "called_irrelevant_tool")
        return out
    schemas = {f["name"]: f for f in problem["functions"]}
    expected = gold["ground_truth"]
    if not calls:
        out["reason"] = "no_call"
    elif cat in ("simple", "multiple"):
        if len(calls) != 1:
            out["reason"] = "wrong_call_count"
        else:
            ok, why = call_ok(calls[0], expected[0], schemas)
            out.update(score=float(ok), reason=why)
    else:
        ok = _matching(calls, expected, schemas)
        out.update(score=float(ok), reason=None if ok else
                   ("wrong_call_count" if len(calls) != len(expected) else "mismatch"))
    # lenient: any call that matches one expected call (partial credit for multi-call tasks)
    out["lenient_score"] = float(out["score"] == 1.0 or any(call_ok(c, e, schemas)[0] for c in calls for e in expected))
    return out


def render_tool(problem):
    return problem["question"]


def gold_response_tool(problem, gold):
    if problem["category"] == "irrelevance":
        return "None of the available functions can help with this request."
    parts = []
    for call in gold["ground_truth"]:
        (fname, params), = call.items()
        args = "".join(f"<parameter={k}>\n{v[0] if isinstance(v[0], str) else json.dumps(v[0])}\n</parameter>\n"
                       for k, v in params.items() if v and v[0] != "" and not isinstance(v[0], dict))
        for k, v in params.items():          # nested dict values: first allowed value of each key
            if v and isinstance(v[0], dict):
                d = {kk: vv[0] for kk, vv in v[0].items() if vv and vv[0] != ""}
                args += f"<parameter={k}>\n{json.dumps(d)}\n</parameter>\n"
        parts.append(f"<tool_call>\n<function={fname}>\n{args}</function>\n</tool_call>")
    return "\n".join(parts)
