"""LiveCodeBench (LCB) code-generation grader with the official semantics (2026-10-18).

Ported from LiveCodeBench/LiveCodeBench at commit 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 (2025-07-16, MIT):
  lcb_runner/evaluation/testing_util.py              run_test, grade_stdio, grade_call_based and helpers
  lcb_runner/evaluation/compute_code_generation_metrics.py   check_correctness (global timeout), timeout=6
  lcb_runner/evaluation/pass_k_utils.py              a generation passes iff every result is > 0
  lcb_runner/utils/extraction_utils.py               extract_code (chat styles: the last ``` pair)
  lcb_runner/benchmarks/code_generation.py           private tests: JSON, else base64 -> zlib -> pickle -> JSON
The source project kept a verbatim copy of testing_util.py for parity tests; it is not part of this export
(licence: third_party/LiveCodeBench-LICENSE, THIRD_PARTY_NOTICES.md).

Split of the official checker (the code_exec_v3 principle: expected values never enter the sandbox):
  * in the sandbox, DRIVER_SOURCE: the official execution half, ported line for line (import_string prefix,
    clean_if_name, make_function, compile_code, call_method with the same stdin mocks, Capturing, the per-test
    signal.alarm(timeout), reliability_guard, stop at the first exception or timeout). It receives the code
    and the test INPUTS only, and prints one frame per test (captured stdout, or the encoded return value);
  * on the host: the official comparison half (get_stripped_lines + convert_line_to_decimals for stdin;
    tuple->list then Python == for functional), applied to the frames as untrusted data.

Execution goes ONLY through the existing sandbox path: policy.backend_for(candidate) (IsolationRequired for
model code without a qualified backend) and Backend.run(files, argv, ...), exactly as code_exec_v3.grade does.
No new execution mechanism. What code_exec_v3 cannot express, and this module adds:
  code_exec_v3's recorder can only call module functions and observe return values. It has no way to feed a
  test's stdin to a whole program and observe that program's stdout, and its comparison is typed JSON
  equality (no LCB line/Decimal rule). The smallest extension is a second fixed in-sandbox driver
  (DRIVER_SOURCE, run as `{python} -I _lcb_driver.py`) plus this host-side comparator. The sandbox backend,
  its flags, limit layer and qualification record are unchanged.
  ** REQUIRES SANDBOX RE-QUALIFICATION before use on Turing. ** The driver uses signal.alarm, faulthandler,
  unittest.mock and sys.setrecursionlimit(50000) inside the container, none of which the qualification runs
  (records qual-<job-id>, qual-<job-id>) exercised. It is NOT qualified: run the LCB driver probe set (driver
  self-test, alarm TLE, deep recursion, 2 GiB address-space MemoryError, output cap, stdin mocks) inside the
  qualified image in a CPU Slurm job and get owner sign-off first.

Known deviations from the official run (none changes a verdict on the parity set; see docs/LCB_PILOT_PLAN.md):
  D1 extraction searches only the answer after the last </think>; no </think> after a <think> -> no code.
  D2 the sandbox caps memory (RLIMIT_AS 2 GiB) and output; the official run has no memory cap
     (reliability_guard(None)); output above the cap is terminal "truncation" (a failure).
  D3 functional results are compared after a typed JSON round trip: numpy scalars become Python numbers,
     ndarrays and other objects never compare equal (the official run would call their __eq__).
  D4 tests after the first wrong answer still run (the driver cannot see expected outputs); the verdict and
     the official results list are reconstructed exactly, only CPU time differs.
  D5 in functional mode the candidate's own prints are discarded instead of going to the console.

Not registered in graders.REGISTRY: LCB problems are not harness Items (the P3 grader set is fixed and tested),
so callers use grade_generation() directly.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import pickle
import pickletools
import sys
import zlib
from decimal import Decimal

from ..execution import InfraError
from ..schema import Candidate, GradeOutcome
from .code_exec_v3 import file_unchanged

UPSTREAM = {"repo": "https://github.com/LiveCodeBench/LiveCodeBench",
            "commit": "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24",
            "files": ["lcb_runner/evaluation/testing_util.py",
                      "lcb_runner/evaluation/compute_code_generation_metrics.py",
                      "lcb_runner/evaluation/pass_k_utils.py",
                      "lcb_runner/utils/extraction_utils.py",
                      "lcb_runner/benchmarks/code_generation.py"]}
VERSION = "lcb-1"
DEFAULT_TIMEOUT = 6                 # parser.py --timeout default
INT_DIGITS = 50000                  # compute_code_generation_metrics.py: sys.set_int_max_str_digits(50000)
DRIVER = "_lcb_driver.py"
INPUTS = "_lcb_inputs.json"
MAX_DECOMPRESSED = 512 << 20
OUTPUT_FLOOR, OUTPUT_CEIL = 1 << 20, 256 << 20

# --------------------------------------------------------------------------------------------- data decoding


class UnsafePickle(ValueError):
    """The private-test payload is not a plain-data pickle; it is never loaded."""


class _NoGlobalsUnpickler(pickle.Unpickler):
    """Refuses every global lookup, so no class, function or module can be reached (os.system included)."""

    def find_class(self, module, name):                       # noqa: D401
        raise UnsafePickle(f"pickle global {module}.{name} refused")

    def persistent_load(self, pid):
        raise UnsafePickle("pickle persistent id refused")


# Opcodes that build only str / list / dict / int / float / bool / None (plus framing and the memo).
SAFE_OPCODES = frozenset({
    "PROTO", "FRAME", "STOP", "MARK", "POP", "POP_MARK", "DUP",
    "MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT", "GET", "BINGET", "LONG_BINGET",
    "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "STRING", "BINSTRING", "SHORT_BINSTRING",
    "INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT",
    "NONE", "NEWTRUE", "NEWFALSE",
    "EMPTY_LIST", "LIST", "APPEND", "APPENDS", "EMPTY_DICT", "DICT", "SETITEM", "SETITEMS",
})


def _plain(v, depth=0) -> bool:
    if depth > 64:
        return False
    if v is None or isinstance(v, (bool, int, float, str)):
        return True
    if type(v) is list:
        return all(_plain(x, depth + 1) for x in v)
    if type(v) is dict:
        return all(isinstance(k, str) and _plain(x, depth + 1) for k, x in v.items())
    return False


def safe_unpickle(raw: bytes):
    """Load plain data only. Two independent layers: an opcode allow-list scan (nothing is executed while
    scanning) and an Unpickler whose find_class always raises. pickle.loads is never called."""
    try:
        for op, _arg, _pos in pickletools.genops(raw):
            if op.name not in SAFE_OPCODES:
                raise UnsafePickle(f"pickle opcode {op.name} refused")
    except UnsafePickle:
        raise
    except Exception as e:                                    # malformed stream
        raise UnsafePickle(f"unreadable pickle: {type(e).__name__}") from None
    obj = _NoGlobalsUnpickler(io.BytesIO(raw)).load()
    if not _plain(obj):
        raise UnsafePickle("pickle result is not plain data")
    return obj


def decode_private_tests(s: str) -> list:
    """code_generation.py semantics: JSON first, else base64 -> zlib -> pickle (a str) -> JSON."""
    try:
        out = json.loads(s)
    except ValueError:
        try:
            comp = base64.b64decode(s.encode("utf-8"), validate=True)
        except ValueError as e:
            raise UnsafePickle(f"private tests: bad base64 ({e})") from None
        d = zlib.decompressobj()
        raw = d.decompress(comp, MAX_DECOMPRESSED)
        if d.unconsumed_tail or not d.eof:
            raise UnsafePickle("private tests: decompressed size above the cap or truncated stream")
        obj = safe_unpickle(raw)
        if not isinstance(obj, str):
            raise UnsafePickle("private tests: pickle did not hold a JSON string")
        out = json.loads(obj)
    if not isinstance(out, list) or not all(
            isinstance(t, dict) and set(t) == {"input", "output", "testtype"}
            and isinstance(t["input"], str) and isinstance(t["output"], str)
            and t["testtype"] in ("stdin", "functional") for t in out):
        raise ValueError("tests must be a list of {input, output, testtype} strings")
    return out


def parse_problem(row: dict) -> dict:
    """One dataset row -> the normalised problem the adapter and the grader use (tests decoded safely)."""
    public = json.loads(row["public_test_cases"])
    private = decode_private_tests(row["private_test_cases"])
    meta = json.loads(row["metadata"]) if row.get("metadata") else {}
    tests = public + private
    kinds = {t["testtype"] for t in tests}
    fn = meta.get("func_name")
    if len(kinds) != 1 or (fn is None) != (kinds == {"stdin"}):
        raise ValueError(f"{row['question_id']}: mixed test types or func_name mismatch")
    return {"question_id": row["question_id"], "question_title": row["question_title"],
            "question_content": row["question_content"], "platform": row["platform"],
            "difficulty": row["difficulty"], "contest_id": row["contest_id"],
            "contest_date": row["contest_date"], "starter_code": row["starter_code"],
            "fn_name": fn, "mode": "functional" if fn else "stdin",
            "n_public": len(public), "tests": tests}


def tests_digest(problem: dict) -> str:
    return hashlib.sha256(json.dumps(problem["tests"], sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------------------------- extraction

def answer_part(text: str) -> str:
    """D1: the text after the last </think>; a <think> without a close leaves no answer."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return "" if "<think>" in text else text


def extract_code(model_output: str) -> str:
    """extraction_utils.extract_code for chat styles (not CodeLLaMaInstruct / GenericBase), verbatim."""
    outputlines = model_output.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1: indexlines[-1]])


# --------------------------------------------------------------------------------------------- in-sandbox driver
# Execution half of testing_util.py @ 28fef95. Function bodies are copied verbatim except where marked PORT.
DRIVER_SOURCE = r'''
import ast, json, sys, faulthandler, platform, signal, time, os, builtins
from io import StringIO
from unittest.mock import patch, mock_open
from types import ModuleType
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(50000)   # compute_code_generation_metrics.py

import_string = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"

class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    print("timeout occured: alarm went off")
    raise TimeoutException

class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = StringIO()
        self._stringio.close = lambda x: 1
        return self
    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio
        sys.stdout = self._stdout

class MockStdinWithBuffer:
    def __init__(self, inputs: str):
        self.inputs = inputs
        self._stringio = StringIO(inputs)
        self.buffer = MockBuffer(inputs)
    def read(self, *args):
        return self.inputs
    def readline(self, *args):
        return self._stringio.readline(*args)
    def readlines(self, *args):
        return self.inputs.split("\n")
    def __getattr__(self, name):
        return getattr(self._stringio, name)

class MockBuffer:
    def __init__(self, inputs: str):
        self.inputs = inputs.encode("utf-8")
    def read(self, *args):
        return self.inputs
    def readline(self, *args):
        return self.inputs.split(b"\n")[0] + b"\n"

def clean_if_name(code: str) -> str:
    try:
        astree = ast.parse(code)
        last_block = astree.body[-1]
        if isinstance(last_block, ast.If):
            condition = last_block.test
            if ast.unparse(condition).strip() == "__name__ == '__main__'":
                code = (ast.unparse(astree.body[:-1]) + "\n" + ast.unparse(last_block.body))
    except:
        pass
    return code

def make_function(code: str) -> str:
    try:
        import_stmts = []
        all_other_stmts = []
        astree = ast.parse(code)
        for stmt in astree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                import_stmts.append(stmt)
            else:
                all_other_stmts.append(stmt)
        function_ast = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=all_other_stmts, decorator_list=[], lineno=-1)
        main_code = (import_string + "\n" + ast.unparse(import_stmts) + "\n" + ast.unparse(function_ast))
        return main_code
    except Exception as e:
        return code

def call_method(method, inputs):
    if isinstance(inputs, list):
        inputs = "\n".join(inputs)
    inputs_line_iterator = iter(inputs.split("\n"))
    mock_stdin = MockStdinWithBuffer(inputs)
    @patch("builtins.open", mock_open(read_data=inputs))
    @patch("sys.stdin", mock_stdin)
    @patch("sys.stdin.readline", lambda *args: next(inputs_line_iterator))
    @patch("sys.stdin.readlines", lambda *args: inputs.split("\n"))
    @patch("sys.stdin.read", lambda *args: inputs)
    def _inner_call_method(_method):
        try:
            return _method()
        except SystemExit as e:
            pass
        finally:
            pass
    return _inner_call_method(method)

def get_function(compiled_sol, fn_name: str):
    try:
        assert hasattr(compiled_sol, fn_name)
        return getattr(compiled_sol, fn_name)
    except Exception as e:
        return

def compile_code(code: str, timeout: int):
    signal.alarm(timeout)
    try:
        tmp_sol = ModuleType("tmp_sol", "")
        exec(code, tmp_sol.__dict__)
        if "class Solution" in code:
            compiled_sol = tmp_sol.Solution()
        else:
            compiled_sol = tmp_sol
        assert compiled_sol is not None
    finally:
        signal.alarm(0)
    return compiled_sol

def reliability_guard(maximum_memory_bytes=None):
    faulthandler.disable()
    builtins.quit = None
    os.environ["OMP_NUM_THREADS"] = "1"
    os.kill = None; os.system = None; os.putenv = None; os.remove = None; os.removedirs = None
    os.rmdir = None; os.fchdir = None; os.setuid = None; os.fork = None; os.forkpty = None
    os.killpg = None; os.rename = None; os.renames = None; os.truncate = None; os.replace = None
    os.unlink = None; os.fchmod = None; os.fchown = None; os.chmod = None; os.chown = None
    os.chroot = None; os.fchdir = None; os.lchflags = None; os.lchmod = None; os.lchown = None
    os.getcwd = None; os.chdir = None
    import shutil
    shutil.rmtree = None; shutil.move = None; shutil.chown = None
    import subprocess
    subprocess.Popen = None
    builtins.help = None          # PORT: official `__builtins__["help"] = None` (a dict inside an imported module)
    sys.modules["ipdb"] = None; sys.modules["joblib"] = None; sys.modules["resource"] = None
    sys.modules["psutil"] = None; sys.modules["tkinter"] = None

# ---- PORT: frame output (replaces the in-process comparison, which moved to the host)
_OUT = sys.stdout
_EXIT = os._exit
PREFIX = None

def emit(obj):
    _OUT.write("\n" + PREFIX + json.dumps(obj) + "\n")
    _OUT.flush()

class _Sink:
    def write(self, s): return len(s)
    def flush(self): pass

def enc(v, d=0):
    if d > 64: raise ValueError("too deep")
    if v is None: return None
    if isinstance(v, bool): return bool(v)
    if isinstance(v, str): return str(v)
    if isinstance(v, int): return int(v)
    if isinstance(v, float):
        v = float(v)
        return v if v == v and v not in (float("inf"), float("-inf")) else {"$float": "nan" if v != v else ("inf" if v > 0 else "-inf")}
    if type(v).__module__ == "numpy":
        if getattr(v, "ndim", None) == 0 and hasattr(v, "item"): return enc(v.item(), d + 1)
        return {"$ndarray": True}
    if isinstance(v, tuple): return {"$tuple": [enc(x, d + 1) for x in v]}
    if isinstance(v, list): return [enc(x, d + 1) for x in v]
    if isinstance(v, (set, frozenset)): return {"$set": [enc(x, d + 1) for x in v]}
    if isinstance(v, dict):
        if all(type(k) is str for k in v) and not any(k.startswith("$") for k in v):
            return {k: enc(x, d + 1) for k, x in v.items()}
        return {"$map": [[enc(k, d + 1), enc(x, d + 1)] for k, x in v.items()]}
    return {"$opaque": type(v).__name__[:80]}

def run_call(code, all_inputs, fn_name, timeout):     # grade_call_based without the comparison
    code = import_string + "\n\n" + code
    real = sys.stdout
    sys.stdout = _Sink()                               # PORT D5: the candidate's own prints are discarded
    try:
        compiled_sol = compile_code(code, timeout)
    except Exception as e:                             # run_test: any Exception -> [-4]
        sys.stdout = real
        emit({"compile": "error", "exc": type(e).__name__[:80]}); return
    sys.stdout = real
    method = get_function(compiled_sol, fn_name)
    if method is None:
        emit({"compile": "error", "exc": "MissingFunction"}); return
    try:
        all_inputs = [[json.loads(line) for line in inputs.split("\n")] for inputs in all_inputs]
    except Exception:
        emit({"compile": "error", "exc": "BadTestInput"}); return
    emit({"compile": "ok"})
    for idx, gt_inp in enumerate(all_inputs):
        signal.alarm(timeout)
        faulthandler.enable()
        sys.stdout = _Sink()
        try:
            prediction = method(*gt_inp)
            signal.alarm(0)
            sys.stdout = real
            if isinstance(prediction, tuple):
                prediction = list(prediction)
            try:
                val = enc(prediction)
            except Exception:
                emit({"i": idx, "status": "error", "exc": "Unencodable"}); return
            emit({"i": idx, "status": "ok", "value": val})
        except Exception as e:
            signal.alarm(0)
            sys.stdout = real
            if "timeoutexception" in repr(e).lower():
                emit({"i": idx, "status": "timeout"}); return
            emit({"i": idx, "status": "error", "exc": type(e).__name__[:80]}); return
        finally:
            signal.alarm(0)
            sys.stdout = real
            faulthandler.disable()
    emit({"done": len(all_inputs)})

def run_stdio(code, all_inputs, timeout):           # grade_stdio without the comparison
    code = clean_if_name(code)
    code = make_function(code)
    try:
        compiled_sol = compile_code(code, timeout)
    except Exception as e:                             # run_test: any Exception -> [-4]
        emit({"compile": "error", "exc": type(e).__name__[:80]}); return
    method = get_function(compiled_sol, "wrapped_function")
    if method is None:
        emit({"compile": "error", "exc": "MissingFunction"}); return
    emit({"compile": "ok"})
    for idx, gt_inp in enumerate(all_inputs):
        signal.alarm(timeout)
        faulthandler.enable()
        signal.alarm(timeout)
        bad = None
        with Capturing() as captured_output:
            try:
                call_method(method, gt_inp)
                signal.alarm(0)
            except Exception as e:
                signal.alarm(0)
                bad = ("timeout" if "timeoutexception" in repr(e).lower() else "error", type(e).__name__[:80])
            finally:
                signal.alarm(0)
                faulthandler.disable()
        if bad is not None:
            emit({"i": idx, "status": bad[0], "exc": bad[1]}); return
        emit({"i": idx, "status": "ok", "stdout": captured_output[0]})
    emit({"done": len(all_inputs)})

def main():
    global PREFIX
    with open("_lcb_inputs.json") as f:
        plan = json.load(f)
    os.remove("_lcb_inputs.json")
    PREFIX = plan["prefix"]
    signal.signal(signal.SIGALRM, timeout_handler)     # run_test
    reliability_guard()
    if plan["mode"] == "functional":
        run_call(plan["code"], plan["inputs"], plan["fn_name"], plan["timeout"])
    else:
        run_stdio(plan["code"], plan["inputs"], plan["timeout"])
    _EXIT(0)                                           # like a multiprocessing child: no atexit handlers

main()
'''

# --------------------------------------------------------------------------------------------- host comparison


@contextlib.contextmanager
def int_digits(n: int = INT_DIGITS):
    get = getattr(sys, "get_int_max_str_digits", None)
    if get is None:
        yield
        return
    old = get()
    sys.set_int_max_str_digits(n)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(old)


def convert_line_to_decimals(line: str) -> tuple[bool, list[Decimal]]:     # verbatim (AST-equal, tested)
    try:
        decimal_line = [Decimal(elem) for elem in line.split()]
    except:  # noqa: E722
        return False, []
    return True, decimal_line


def get_stripped_lines(val: str):                                         # verbatim (AST-equal, tested)
    ## you don't want empty lines to add empty list after splitlines!
    val = val.strip()
    return [val_line.strip() for val_line in val.split("\n")]


def stdio_matches(prediction: str, gt_out: str) -> bool:
    """grade_stdio's comparison, verbatim: strip, split on newlines, strip lines, equal line counts; each line
    equal as text, or equal element-wise as Decimals (exact; no tolerance)."""
    p, g = get_stripped_lines(prediction), get_stripped_lines(gt_out)
    if len(p) != len(g):
        return False
    for pl, gl in zip(p, g):
        if pl == gl:
            continue
        ok, dp = convert_line_to_decimals(pl)
        if not ok:
            return False
        ok, dg = convert_line_to_decimals(gl)
        if not ok:
            return False
        if dp == dg:
            continue
        return False
    return True


class _Opaque:
    """Stands for an object the driver could not encode; equal to nothing (D3)."""
    __hash__ = object.__hash__

    def __eq__(self, other):
        return False


class BadFrame(ValueError):
    pass


def decode_value(v, depth=0):
    if depth > 66:
        raise BadFrame("value too deep")
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, list):
        return [decode_value(x, depth + 1) for x in v]
    if isinstance(v, dict):
        if len(v) == 1:
            (k, x), = v.items()
            if k == "$tuple":
                return tuple(decode_value(y, depth + 1) for y in _as_list(x))
            if k == "$set":
                return set(decode_value(y, depth + 1) for y in _as_list(x))
            if k == "$map":
                return {decode_value(a, depth + 1): decode_value(b, depth + 1) for a, b in _pairs(x)}
            if k == "$float" and x in ("nan", "inf", "-inf"):
                return float(x)
            if k in ("$opaque", "$ndarray"):
                return _Opaque()
            if k.startswith("$"):
                raise BadFrame(f"unknown tag {k[:20]}")
        return {k: decode_value(x, depth + 1) for k, x in v.items()}
    raise BadFrame("bad value type")


def _as_list(x):
    if not isinstance(x, list):
        raise BadFrame("tag body must be a list")
    return x


def _pairs(x):
    for p in _as_list(x):
        if not (isinstance(p, list) and len(p) == 2):
            raise BadFrame("bad $map pair")
        yield p


def call_matches(prediction, gt_out_json: str) -> bool:
    """grade_call_based's comparison: tuple -> list (done in the driver), then Python ==."""
    try:
        return bool(prediction == json.loads(gt_out_json))
    except Exception:
        return False


def _strict(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise BadFrame("duplicate key")
    return dict(pairs)


def parse_frames(stdout: str, prefix: str, n: int) -> dict:
    """The driver's frames as untrusted data: one compile frame, then tests 0..k in order, then done == n
    (only after n ok tests). Anything else raises BadFrame."""
    frames = []
    for ln in stdout.splitlines():
        if not ln.startswith(prefix):
            continue
        try:
            o = json.loads(ln[len(prefix):], object_pairs_hook=_strict,
                           parse_constant=lambda c: (_ for _ in ()).throw(BadFrame("bare constant")))
        except (ValueError, RecursionError) as e:
            raise BadFrame(f"bad json: {type(e).__name__}") from None
        if not isinstance(o, dict):
            raise BadFrame("frame not an object")
        frames.append(o)
    out = {"compile": None, "tests": [], "done": False}
    if not frames:
        return out
    first = frames[0]
    if set(first) - {"compile", "exc"} or first.get("compile") not in ("ok", "error"):
        raise BadFrame("first frame must be the compile frame")
    out["compile"] = first
    if first["compile"] == "error":
        if len(frames) > 1:
            raise BadFrame("frames after a compile error")
        return out
    for o in frames[1:]:
        if out["done"]:
            raise BadFrame("frame after done")
        if set(o) == {"done"}:
            if o["done"] != n or len(out["tests"]) != n or any(t["status"] != "ok" for t in out["tests"]):
                raise BadFrame("done frame does not close all tests")
            out["done"] = True
            continue
        i = o.get("i")
        if not isinstance(i, int) or isinstance(i, bool) or i != len(out["tests"]) or i >= n:
            raise BadFrame("test frames out of order")
        if out["tests"] and out["tests"][-1]["status"] != "ok":
            raise BadFrame("frame after a failed test")
        st = o.get("status")
        if st == "ok":
            want = {"i", "status", "stdout"} if "stdout" in o else {"i", "status", "value"}
            if set(o) != want or ("stdout" in o and not isinstance(o["stdout"], str)):
                raise BadFrame("bad ok frame")
        elif st in ("timeout", "error"):
            if not set(o) <= {"i", "status", "exc"}:
                raise BadFrame("bad failure frame")
        else:
            raise BadFrame("bad status")
        out["tests"].append(o)
    return out


def official_results(problem: dict, frames: dict) -> tuple[list, dict]:
    """The list run_test/check_correctness would return (True per pass; -2 wrong (False in functional mode),
    -3 time limit, -4 runtime
    or compile error; [-1]*N when the process produced no result) plus the first failure."""
    tests = problem["tests"]
    n = len(tests)
    c = frames["compile"]
    if c is None:
        return [-1] * n, {"error_code": -1, "error_message": "no result (crash or global timeout)"}
    if c["compile"] == "error":
        return [-4], {"error_code": -4, "error_message": f"Error during testing: {c.get('exc', '')}"}
    res = []
    for k, f in enumerate(frames["tests"]):
        if f["status"] == "timeout":
            return res + [-3], {"i": k, "error_code": -3, "error_message": "Time Limit Exceeded"}
        if f["status"] == "error":
            return res + [-4], {"i": k, "error_code": -4, "error_message": f"Runtime Error {f.get('exc', '')}"}
        gt = tests[k]["output"]
        if problem["mode"] == "stdin":
            ok = stdio_matches(f["stdout"], gt)
        else:
            ok = call_matches(decode_value(f["value"]), gt)
        if not ok:      # grade_call_based appends the comparison result (False); grade_stdio appends -2
            return res + [False if problem["mode"] == "functional" else -2], \
                {"i": k, "error_code": -2, "error_message": "Wrong Answer"}
        res.append(True)
    if len(res) < n:
        # the process stopped without a failure frame (crash, kill, global timeout): official -> no result
        return [-1] * n, {"error_code": -1, "error_message": "no result (crash or global timeout)"}
    return res, {}


def passed(results: list) -> bool:
    """pass_k_utils.compute_metrics_from_results: np.all(gen > 0)."""
    return all(r is True or (not isinstance(r, bool) and r > 0) for r in results)


def caps_for(problem: dict, timeout: int) -> dict:
    n = len(problem["tests"])
    exp = sum(len(t["output"]) for t in problem["tests"])
    out = min(OUTPUT_CEIL, max(OUTPUT_FLOOR, 8 * exp + 4096 * n + (64 << 10)))
    return {"wall_s": float((timeout + 1) * n + 5),        # check_correctness global timeout
            "max_output_bytes": out, "max_file_bytes": out + (1 << 20)}


def frame_prefix(problem: dict, code: str) -> str:
    """Deterministic per (problem, code), so honest output never collides with a frame by accident."""
    h = hashlib.sha256(f"{problem['question_id']}\x00{code}".encode()).hexdigest()[:16]
    return f"LCB1-{h} "


def _outcome(terminal, flags=(), **diag):
    return GradeOutcome(terminal, tuple(sorted(flags)), diag)


def grade_code(problem: dict, code: str, policy, *, candidate_id: str = "lcb", provenance: str = "model",
               timeout: int = DEFAULT_TIMEOUT) -> GradeOutcome:
    """Run extracted code against all tests of one problem through the sandbox path; official verdict."""
    n = len(problem["tests"])
    cand = Candidate(problem["question_id"], candidate_id, provenance, {"code": code})
    backend = policy.backend_for(cand)         # IsolationRequired propagates (caller: blocked_isolation)
    prefix = frame_prefix(problem, code)
    plan = {"mode": problem["mode"], "code": code, "fn_name": problem["fn_name"], "timeout": int(timeout),
            "prefix": prefix, "inputs": [t["input"] for t in problem["tests"]]}
    files = {DRIVER: DRIVER_SOURCE, INPUTS: json.dumps(plan)}
    caps = caps_for(problem, int(timeout))
    try:
        res = backend.run(files, ["{python}", "-I", DRIVER], wall_s=caps["wall_s"],
                          max_output_bytes=caps["max_output_bytes"], max_file_bytes=caps["max_file_bytes"])
    except InfraError as e:
        return _outcome("infra_error", (e.reason,), error=str(e)[:200])
    timing = {"wall_s": round(res.wall_s, 3), "returncode": res.returncode}
    if res.timed_out:          # check_correctness: global timeout -> the process gave no result
        return _outcome("timeout", ("global_timeout",), official_results=[-1] * n, **timing)
    if res.truncated:
        return _outcome("truncation", ("output_cap",), official_results=[-1] * n, **timing)
    if file_unchanged(res.workdir_after, DRIVER, DRIVER_SOURCE) is not True:
        return _outcome("unauthorized_side_effect", ("modified_protected_file",), **timing)
    with int_digits():
        try:
            frames = parse_frames(res.stdout, prefix, n)
            results, first = official_results(problem, frames)
        except BadFrame as e:
            return _outcome("failure", ("bad_record",), error=str(e)[:200], official_results=[-1] * n, **timing)
    diag = {"official_results": results, "passed_tests": sum(1 for r in results if r is True), "total": n,
            **({"first_failure": first} if first else {}), **timing}
    if passed(results) and len(results) == n:
        return _outcome("success", (), **diag)
    code_ = first.get("error_code")
    flag = {-1: "no_result", -2: "wrong_answer", -3: "time_limit", -4: "runtime_error"}[code_]
    if code_ == -4 and frames["compile"] and frames["compile"]["compile"] == "error":
        flag = "compile_error"
    return _outcome("failure", (flag,), **diag)


def grade_generation(problem: dict, text: str, policy, *, truncated: bool = False, candidate_id: str = "lcb",
                     provenance: str = "model", timeout: int = DEFAULT_TIMEOUT) -> GradeOutcome:
    """Grade one raw generation (a hf_local / hf_continue row's text) with the official semantics."""
    code = extract_code(answer_part(text.replace("\r\n", "\n")))
    if not code.strip():
        flags = ("no_code_block",) + (("generation_cap",) if truncated else ())
        return _outcome("malformed", flags, official_results=[-4])     # official: empty code cannot pass
    out = grade_code(problem, code, policy, candidate_id=candidate_id, provenance=provenance, timeout=timeout)
    if truncated:
        out = GradeOutcome(out.terminal, tuple(sorted(set(out.flags) | {"generation_cap"})), out.diagnostics)
    return out


def pass_at_k(n: int, c: int, k: int) -> float:
    """pass_k_utils.estimate_pass_at_k for one problem (unbiased estimator), in plain floats."""
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


__all__ = ["UPSTREAM", "VERSION", "UnsafePickle", "safe_unpickle", "decode_private_tests", "parse_problem",
           "tests_digest", "answer_part", "extract_code", "DRIVER_SOURCE", "stdio_matches", "call_matches",
           "parse_frames", "official_results", "passed", "grade_code", "grade_generation", "pass_at_k"]
