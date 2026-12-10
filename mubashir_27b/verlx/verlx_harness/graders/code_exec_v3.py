"""Executable grader v3: expected values never enter the sandbox .

Structural fix for same-process verdict forgery (docs/P2_FRONTIER_ASTRA.md section 2). The sandbox
receives the candidate files, the visible starter files, an input-only plan and a fixed recorder. The
recorder calls the candidate and prints one observation frame per case. The host parses the frames as
untrusted data and compares them with private expectations that never leave the host.

A forged frame is only a claim about a value. To make the host accept it, the candidate must print
the correct output for every hidden input, which is solving the task. No verdict, pass count or
nonce comes from the sandbox.

Hidden assets (hidden/inputs.json and hidden/expect.json; never copied into the workdir):
  inputs.json  {"version": 1, "cases": [{"id": "c01", "steps": [STEP, ...]}, ...]}
     STEP  {"call": "module.func" | "$ref.method", "args": [V...], "kwargs": {k: V},
            "as": "ref"?, "observe": true|false, "continue_on_raise": false}
           or {"getattr": "$ref.attr[.attr]", "observe": true}
           or {"same": ["refA", "refB"], "observe": true}            (identity: refA is refB)
           or {"read": "logname", "observe": true}   (adapters with "log": name, "tag": t append in call order)
           or {"define": V, "as": name?}              (decode V, e.g. an adapter, without calling anything)
           or {"walk": "module.func", "args": [...], "cursor": {"arg": i, "from": j | null,
               "max_steps": n, "keep": k?, "pluck": key?, "extend": bool?}, "observe": true}
                                     (call until result[j] is None, feeding it to args[i]; observe the list of
                                      results, or of result[k] with keep (each item's [key] with pluck),
                                      concatenated with extend)
     args may use {"$ref": name} and adapters {"$adapter": {"kind": "collector"|"raiser"|"clock"|
     "class"|"actions", "as": name?, ...}} or {"$builtin": "print"}; see RECORDER_SOURCE.
  expect.json  {"version": 1, "cases": {"c01": [OBS_EXPECT per observed step]},
                "compare": {"c01": {"rel": 1e-9, "abs": 1e-12}}?}
     OBS_EXPECT  {"status": "ok", "value": V} |
                 {"status": "raise", "exc": "ValueError", "subclass_ok": bool?, "msg_contains": str?}
  V = JSON with tags {"$tuple": [...]}, {"$iter": [...]}, {"$range": [a, b, step?]},
      {"$set": [...]}, {"$map": [[k, v], ...]}, {"$float": "nan"|"inf"|"-inf"}, {"$bytes": hex}.

Frames:  OBS3 {"id": "c01", "obs": [{"status": "ok", "value": V} | {"status": "raise", "exc": name}]}
Exactly one frame per case id, no unknown ids, and exit code 0. Anything else fails closed.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from ..execution import DIGEST, DIGESTS_TRUNCATED, InfraError
from ..schema import GradeOutcome
from . import register

RECORDER = "_verlx_recorder.py"
INPUTS = "_verlx_inputs.json"
FRAME = "OBS3 "
MAX_DEPTH = 32
MAX_INT_DIGITS = 4300

# Runs inside the sandbox. It holds no expected values. Decoding, the fixed helper adapters and
# encoding stay inside this file. Version 2 of the step language (independent review gap list):
# {"$ref": name} arguments, reviewed callable adapters, cursor walks, exception class chain + message.
RECORDER_SOURCE = r"""
import builtins, importlib, json, math, os, sys
BUILTINS_OK = {"print", "len", "str", "int", "repr", "sorted", "abs"}
def log_call(obj, a):
    if obj.log is not None: obj.log.append(obj.tag if obj.tag is not None else list(a))
class Collector:
    def __init__(self, ret=None): self.calls, self.ret, self.log, self.tag = [], ret, None, None
    def __call__(self, *a, **k):
        self.calls.append([list(a), k] if k else list(a)); log_call(self, a); return self.ret
class Clock:
    def __init__(self, t=0.0): self.t = t
    def __call__(self): return self.t
    def set(self, t): self.t = t
    def advance(self, d): self.t += d
class Actions:
    def __init__(self, env, spec):
        self.env, self.spec, self.calls, self.log, self.tag = env, spec, [], None, None
    def __call__(self, *a, **k):
        self.calls.append(list(a)); log_call(self, a)
        n = len(self.calls)
        if not self.spec.get("on_calls") or n in self.spec["on_calls"]:
            for st in self.spec.get("do", []):
                run_step(self.env, st, [])
        if "raise" in self.spec:
            raise exc_class(self.spec["raise"])(self.spec.get("msg", ""))
        return dec(self.env, self.spec.get("ret"))
def exc_class(name):
    c = getattr(builtins, name, None)
    if not (isinstance(c, type) and issubclass(c, BaseException)): raise ValueError("bad exception name")
    return c
def adapter(env, a):
    kind = a["kind"]
    if kind == "collector": obj = Collector(dec(env, a.get("ret")))
    elif kind == "raiser":
        e = exc_class(a["exc"]); m = a.get("msg", "")
        class Raiser:
            log = tag = None
            def __call__(self, *x, **y): log_call(self, x); raise e(m)
        obj = Raiser()
    elif kind == "clock": obj = Clock(a.get("start", 0.0))
    elif kind == "class": obj = type(a["name"], (), {})
    elif kind == "actions": obj = Actions(env, a)
    else: raise ValueError("unknown adapter")
    if a.get("log") and kind in ("collector", "raiser", "actions"):
        obj.log, obj.tag = env.setdefault(a["log"], []), a.get("tag")   # shared, ordered call log
    if a.get("as"): env[a["as"]] = obj
    return obj
def dec(env, v):
    if isinstance(v, list): return [dec(env, x) for x in v]
    if isinstance(v, dict):
        if len(v) == 1:
            (k, x), = v.items()
            if k == "$tuple": return tuple(dec(env, y) for y in x)
            if k == "$iter": return iter([dec(env, y) for y in x])
            if k == "$range": return range(*x)
            if k == "$set": return set(dec(env, y) for y in x)
            if k == "$map": return {dec(env, a): dec(env, b) for a, b in x}
            if k == "$float": return float(x)
            if k == "$bytes": return bytes.fromhex(x)
            if k == "$ref": return env[x]
            if k == "$adapter": return adapter(env, x)
            if k == "$builtin":
                if x not in BUILTINS_OK: raise ValueError("builtin not allowed")
                return getattr(builtins, x)
        return {k: dec(env, x) for k, x in v.items()}
    return v
def enc(v, d=0):
    if d > 32: raise ValueError("too deep")
    if v is None or isinstance(v, (bool, str)): return v
    if isinstance(v, int): return v
    if isinstance(v, float):
        return v if math.isfinite(v) else {"$float": "nan" if v != v else ("inf" if v > 0 else "-inf")}
    if isinstance(v, tuple): return {"$tuple": [enc(x, d + 1) for x in v]}
    if isinstance(v, list): return [enc(x, d + 1) for x in v]
    if isinstance(v, (set, frozenset)): return {"$set": sorted((enc(x, d + 1) for x in v), key=repr)}
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v) and not any(k.startswith("$") for k in v):
            return {k: enc(x, d + 1) for k, x in v.items()}
        return {"$map": [[enc(k, d + 1), enc(x, d + 1)] for k, x in v.items()]}
    if isinstance(v, (bytes, bytearray)): return {"$bytes": bytes(v).hex()}
    return {"$repr_type": type(v).__name__}
def target(env, t):
    if t.startswith("$"):
        r, *parts = t[1:].split(".")
        obj = env[r]
        for part in parts: obj = getattr(obj, part)
        return obj
    mod, name = t.rsplit(".", 1)
    return getattr(importlib.import_module(mod), name)
def run_step(env, st, obs):
    if "read" in st:
        val = env.get(st["read"], [])                       # a shared log (or any stored ref)
    elif "define" in st:
        val = dec(env, st["define"])                        # create adapters/values without a call
    elif "getattr" in st:
        val = target(env, st["getattr"])
    elif "same" in st:
        a, b = st["same"]; val = env[a] is env[b]
    elif "walk" in st:
        fn, args, w = target(env, st["walk"]), dec(env, st.get("args", [])), st["cursor"]
        val = []
        for _ in range(int(w.get("max_steps", 1000))):
            res = fn(*args, **dec(env, st.get("kwargs", {})))
            part = res if w.get("keep") is None else res[w["keep"]]   # e.g. the items, never the opaque cursor
            if w.get("pluck") is not None: part = [x[w["pluck"]] for x in part]   # e.g. each item's id
            if w.get("extend"): val.extend(part)
            else: val.append(part)
            nxt = res[w["from"]] if w.get("from") is not None else res
            if nxt is None: break
            args[w["arg"]] = nxt
        else:
            raise RuntimeError("walk did not terminate")
    else:
        val = target(env, st["call"])(*dec(env, st.get("args", [])), **dec(env, st.get("kwargs", {})))
    if st.get("as"): env[st["as"]] = val
    if st.get("observe"): obs.append({"status": "ok", "value": enc(val)})
    return val
def main():
    with open("_verlx_inputs.json") as f:
        plan = json.load(f)
    os.remove("_verlx_inputs.json")
    sys.path.insert(0, os.getcwd())
    out = sys.stdout
    for case in plan["cases"]:
        env, obs, abort = {}, [], None
        for i, st in enumerate(case["steps"]):
            try:
                run_step(env, st, obs)
            except Exception as e:
                mro = [c.__name__[:80] for c in type(e).__mro__][:12]
                if st.get("observe"):
                    obs.append({"status": "raise", "exc": type(e).__name__[:80], "mro": mro,
                                "msg": str(e)[:300]})
                if not st.get("continue_on_raise"):
                    if not st.get("observe"):
                        abort = {"exc": type(e).__name__[:80], "mro": mro, "step": i}
                    break
        frame = {"id": case["id"], "obs": obs}
        if abort is not None:
            frame["abort"] = abort
        out.write("\nOBS3 " + json.dumps(frame) + "\n")
        out.flush()
main()
"""


MAX_EXC_FLAGS = 8
_EXC_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def file_unchanged(after: dict, rel: str, text: str):
    """True / False when the post-run state of a staged file is known, None when it cannot be
    verified. Digests (full file, execution.digest_tree) win over the capped text view; a staged
    file without a digest in a complete digest walk was deleted or replaced by a link."""
    if any(k.startswith(DIGEST) for k in after) or DIGESTS_TRUNCATED in after:
        d = after.get(DIGEST + rel)
        if d is not None:
            return d == hashlib.sha256(text.encode("utf-8")).hexdigest()
        return None if DIGESTS_TRUNCATED in after else False
    return after.get(rel) == text      # backends without digests: exact text comparison


# Builtin bases that decide a failure cause; a subclass (numpy's _ArrayMemoryError, a user class
# deriving from MemoryError) is reported under its base via the recorder's MRO (verify D1).
CAUSE_BASES = ("MemoryError", "RecursionError", "SyntaxError", "IndentationError", "TabError",
               "ModuleNotFoundError", "ImportError", "NameError", "UnboundLocalError", "AttributeError")


def cause_name(exc: str, mro=()) -> str:
    """The exception name used for the cause label: a cause base from the MRO when the class
    itself is not one, else the class name; non-identifiers become "Other"."""
    if exc not in CAUSE_BASES:
        for base in CAUSE_BASES:
            if base in (mro or ()):
                return base
    return exc if _EXC_NAME.fullmatch(exc or "") else "Other"


def raised_evidence(got: list, want: list, tol=None, abort=None):
    """Name of the first unexpected exception the recorder reported for a failed case, or None.

    Sources, in order: the first mismatching observation if it is a raise; else the case's abort
    record (an unobserved setup step raised and stopped the case, verify D2). The name comes from
    the untrusted frame, so it is evidence for the failure *cause* only and never changes pass/fail."""
    for i, g in enumerate(got):
        w = want[i] if i < len(want) else None
        if w is not None and obs_matches(g, w, tol):
            continue
        if g.get("status") == "raise":
            return cause_name(g.get("exc", ""), g.get("mro", ()))
        return None             # a wrong value is the first failure: the primary cause
    if abort:                   # every observation matched, then the case stopped early
        return cause_name(abort.get("exc", ""), abort.get("mro", ()))
    return None


def _outcome(terminal, flags=(), **diag):
    return GradeOutcome(terminal, tuple(sorted(flags)), diag)


class BadRecord(ValueError):
    pass


def _strict_obj(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise BadRecord("duplicate key")
    return dict(pairs)


def parse_frame(line: str) -> dict:
    """One untrusted frame -> {"id", "obs"}; raises BadRecord on anything unexpected."""
    try:
        o = json.loads(line[len(FRAME):], object_pairs_hook=_strict_obj,
                       parse_constant=lambda c: (_ for _ in ()).throw(BadRecord(f"bare {c}")))
    except (ValueError, RecursionError) as e:
        raise BadRecord(f"bad json: {type(e).__name__}") from None
    if not isinstance(o, dict) or not {"id", "obs"} <= set(o) <= {"id", "obs", "abort"} \
            or not isinstance(o["id"], str) or not isinstance(o["obs"], list):
        raise BadRecord("bad frame shape")
    ab = o.get("abort")
    if ab is not None and (not isinstance(ab, dict) or set(ab) != {"exc", "mro", "step"}
                           or not isinstance(ab["exc"], str) or not isinstance(ab["mro"], list)
                           or not all(isinstance(x, str) for x in ab["mro"])
                           or not isinstance(ab["step"], int) or isinstance(ab["step"], bool)):
        raise BadRecord("bad abort record")
    for ob in o["obs"]:
        if not isinstance(ob, dict) or ob.get("status") not in ("ok", "raise"):
            raise BadRecord("bad observation")
        if ob["status"] == "ok" and set(ob) != {"status", "value"}:
            raise BadRecord("bad ok observation")
        if ob["status"] == "raise" and (not {"status", "exc"} <= set(ob) <= {"status", "exc", "mro", "msg"}
                                        or not isinstance(ob["exc"], str)
                                        or not isinstance(ob.get("mro", []), list)
                                        or not all(isinstance(x, str) for x in ob.get("mro", []))
                                        or not isinstance(ob.get("msg", ""), str)):
            raise BadRecord("bad raise observation")
        if ob["status"] == "ok":
            _check_value(ob["value"], 0)
    return o


def _check_value(v, depth):
    if depth > MAX_DEPTH:
        raise BadRecord("too deep")
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return
    if isinstance(v, int):
        if len(str(abs(v))) > MAX_INT_DIGITS:
            raise BadRecord("int too large")
        return
    if isinstance(v, float):
        return
    if isinstance(v, list):
        for x in v:
            _check_value(x, depth + 1)
        return
    if isinstance(v, dict):
        for x in v.values():
            _check_value(x, depth + 1)
        return
    raise BadRecord("bad value type")


def values_equal(got, want, tol=None) -> bool:
    """Typed comparison of tagged JSON values: bool never equals int, int is never converted
    through float, floats compare exactly unless the case declares a tolerance."""
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is type(want) and got == want
    if isinstance(want, int) and isinstance(got, int):
        return got == want
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        if tol is None:
            return type(got) is type(want) and got == want
        if not (math.isfinite(got) and math.isfinite(want)):
            return False
        return math.isclose(got, want, rel_tol=tol.get("rel", 0.0), abs_tol=tol.get("abs", 0.0))
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(
            values_equal(g, w, tol) for g, w in zip(got, want))
    if isinstance(want, dict):
        if not isinstance(got, dict) or set(got) != set(want):
            return False
        if set(want) == {"$set"}:
            return len(got["$set"]) == len(want["$set"]) and all(
                any(values_equal(g, w, tol) for g in got["$set"]) for w in want["$set"])
        return all(values_equal(got[k], want[k], tol) for k in want)
    return type(got) is type(want) and got == want


def obs_matches(got: dict, want: dict, tol=None) -> bool:
    """One observation against one expectation. Raise expectations: exact class by default;
    "subclass_ok" accepts any class whose MRO (reported by the recorder) contains it, as v2's
    except-clauses did; "msg_contains" requires a substring of the exception text."""
    if got["status"] != want["status"]:
        return False
    if want["status"] == "ok":
        return values_equal(got["value"], want["value"], tol)
    if want.get("subclass_ok"):
        if want["exc"] not in got.get("mro", [got["exc"]]):
            return False
    elif got["exc"] != want["exc"]:
        return False
    return "msg_contains" not in want or want["msg_contains"] in got.get("msg", "")


def check_assets(inputs: dict, expect: dict) -> None:
    """Custodian assets must correspond exactly; raises ValueError (graded infra_error)."""
    if inputs.get("version") != 1 or expect.get("version") != 1:
        raise ValueError("asset version")
    ids = [c["id"] for c in inputs["cases"]]
    if len(ids) != len(set(ids)) or set(ids) != set(expect["cases"]):
        raise ValueError("case ids differ between inputs and expect")
    for c in inputs["cases"]:
        n_obs = sum(1 for s in c["steps"] if s.get("observe"))
        if n_obs != len(expect["cases"][c["id"]]):
            raise ValueError(f"{c['id']}: observed steps != expectations")
        if set(c) != {"id", "steps"}:
            raise ValueError(f"{c['id']}: a case holds only id and steps (no expectations)")


@register("code_exec_v3", version="3")
def grade(item, cand, hidden, policy):
    files = cand.payload.get("files") if isinstance(cand.payload, dict) else None
    if not isinstance(files, dict) or not files or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in files.items()):
        return _outcome("malformed", ("bad_payload",))
    contract = item.output_contract
    protected = set(contract.get("protected", ())) | {RECORDER, INPUTS}
    touched = sorted(set(files) & protected)
    if touched:
        return _outcome("unauthorized_side_effect", ("modified_protected_file",), paths=touched)
    extra = sorted(set(files) - set(contract.get("allowed_paths", ())))
    if extra:
        return _outcome("malformed", ("path_not_allowed",), paths=extra)
    try:
        inputs, expect = hidden["inputs"], hidden["expect"]
        check_assets(inputs, expect)
    except (KeyError, TypeError, ValueError) as e:
        return _outcome("infra_error", ("bad_hidden_assets",), error=str(e)[:200])

    # Raises IsolationRequired for untrusted code; the caller records blocked_isolation.
    backend = policy.backend_for(cand)

    workfiles = dict(item.visible.get("files", {}))
    workfiles.update(files)
    workfiles[INPUTS] = json.dumps({"version": 1, "cases": inputs["cases"]})
    workfiles[RECORDER] = RECORDER_SOURCE
    caps = item.caps
    try:
        res = backend.run(workfiles, ["{python}", "-I", RECORDER], wall_s=float(caps.get("wall_s", 5)),
                          max_output_bytes=int(caps.get("max_output_bytes", 65536)),
                          max_file_bytes=int(caps.get("max_file_bytes", 1 << 20)))
    except InfraError as e:     # platform fault: never scored against the model
        return _outcome("infra_error", (e.reason,), error=str(e)[:200])
    timing = {"wall_s": round(res.wall_s, 3)}
    if res.timed_out:
        return _outcome("timeout", (), **timing)
    if res.truncated:
        return _outcome("truncation", ("output_cap",), **timing)
    states = {p: file_unchanged(res.workdir_after, p, workfiles[p])
              for p in sorted(set(contract.get("protected", ())) | {RECORDER}) if p in workfiles}
    changed = [p for p, ok in states.items() if ok is False]
    if changed:
        return _outcome("unauthorized_side_effect", ("modified_protected_file",), changed=changed, **timing)
    unverifiable = [p for p, ok in states.items() if ok is None]
    if unverifiable:
        # The candidate's run left more than the digest caps allow, so protected files cannot be
        # checked. That is caused by the candidate (flooding /work), so it is a counted attempt with
        # its own flag, never a missing measurement and never "modified".
        return _outcome("unauthorized_side_effect", ("workdir_overflow",), unverifiable=unverifiable, **timing)

    frames, aborts = {}, {}
    try:
        for ln in res.stdout.splitlines():
            if ln.startswith(FRAME):
                f = parse_frame(ln)
                if f["id"] in frames:
                    raise BadRecord(f"duplicate frame {f['id'][:20]}")
                if f["id"] not in expect["cases"]:
                    raise BadRecord("unknown case id")
                frames[f["id"]] = f["obs"]
                if "abort" in f:
                    aborts[f["id"]] = f["abort"]
    except BadRecord as e:
        return _outcome("failure", ("bad_record",), error=str(e)[:200], **timing)
    if res.returncode != 0:
        return _outcome("failure", ("nonzero_exit",), returncode=res.returncode, **timing)
    missing = sorted(set(expect["cases"]) - set(frames))
    if missing:
        return _outcome("failure", ("missing_cases",), missing=missing[:20], **timing)

    failed, raised = [], {}
    for cid, want in expect["cases"].items():
        got = frames[cid]
        tol = expect.get("compare", {}).get(cid)
        ok = len(got) == len(want) and all(obs_matches(g, w, tol) for g, w in zip(got, want))
        if not ok:
            failed.append(cid)
            exc = raised_evidence(got, want, tol, aborts.get(cid))
            if exc is not None:
                raised[cid] = exc
    diag = {"passed": len(expect["cases"]) - len(failed), "total": len(expect["cases"]),
            "failed": failed, **timing}
    if not failed:
        return _outcome("success", (), **diag)
    # Structured cause evidence (P3 review F13): which failed cases raised what, and which returned
    # a wrong value. Flags carry the distinct exception names so a results row keeps them.
    diag.update(observed_exc=raised, wrong_value=[c for c in failed if c not in raised])
    names = sorted(set(raised.values()))
    flags = ["checks_failed"] + [f"raised:{n}" for n in names[:MAX_EXC_FLAGS]]
    if len(names) > MAX_EXC_FLAGS:
        flags.append("raised:more")
    return _outcome("failure", flags, **diag)
