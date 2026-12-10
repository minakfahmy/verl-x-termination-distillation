"""Resumable generation runner: suite items -> backend -> append-only raw records.

    python3 -B -m ultron_eval.runner --suite SUITE_DIR --model MODEL.json --gen GEN.json \\
        --split dev --out runs/RUN_ID [--tasks T ...] [--no-variants] [--batch-size 8] \\
        [--limit-per-task K] [--shards 2 --shard 0] [--max-attempts 3] \\
        [--approve-heldout "Phase E approval ..."]
    python3 -B -m ultron_eval.runner --resume runs/RUN_ID --suite SUITE_DIR [--shard 0]

Run directory:
  run.json                  frozen run spec + config_hash (written once, never modified)
  sessions.jsonl            one start and one end event per invocation (host, code, hardware)
  generations/shard-II-of-NN.jsonl   append-only checksummed attempt records (see store.py)
  locks/                    one lock file per shard while a process is writing it

Identity: the spec contains everything that can change a model's outputs (suite hash and item
selection, model identity, generation config, prompt versions, batch size, shard count,
generation-code hash). Creating a run writes it; every later invocation rebuilds it from its
inputs and refuses to continue on any difference, naming the differing fields.

Ordering: items are sorted by item_id, assigned to shard (index % shards), and cut into static
batches of batch_size. Batch membership therefore never depends on what already ran; after an
interruption only the unfinished members of a batch are re-sent (recorded per attempt).
Gold answers are never read here (the fake test backend is the only exception).
"""
import argparse
import json
import os
import signal
import socket
import sys
import time

from .backends import BackendFatalError, FINISH_REASONS, Request, backend_class
from .common import canonical_json, derive_seed, sha256_hex
from .provenance import GENERATION_CODE, code_sha256, git_state, host_info, now_iso
from .store import append_records, item_states, read_records, repair_torn_tail
from .suite import Suite, item_sha256
from .tasks import TASKS

RUN_FORMAT = "ultron-run-1"
EXIT_COMPLETE, EXIT_CONFIG, EXIT_BACKEND_INIT, EXIT_INCOMPLETE = 0, 2, 3, 75

MODEL_FIELDS = {"name": str, "backend": str, "model_id": str, "revision": str}
GEN_FIELDS = {"name": str, "arm": str, "enable_thinking": bool, "do_sample": bool,
              "max_new_tokens": int, "seed": int, "timeout_s": (int, float)}


class RunError(Exception):
    pass


class BackendInitFailed(RunError):
    """The backend could not start (model files, environment, device, load). Recorded as a
    session with status backend_init_failed; nothing was generated."""


def _require(cfg, fields, what):
    if not isinstance(cfg, dict):
        raise RunError(f"{what} config must be a JSON object")
    for k, typ in fields.items():
        if not isinstance(cfg.get(k), typ) or (typ is int and isinstance(cfg[k], bool)):
            raise RunError(f"{what} config: field {k!r} missing or of the wrong type")


def validate_configs(model_cfg, gen_cfg):
    _require(model_cfg, MODEL_FIELDS, "model")
    _require(gen_cfg, GEN_FIELDS, "generation")
    if gen_cfg["max_new_tokens"] <= 0 or gen_cfg["timeout_s"] <= 0:
        raise RunError("generation config: max_new_tokens and timeout_s must be positive")
    if gen_cfg["do_sample"] and not all(isinstance(gen_cfg.get(k), (int, float))
                                        for k in ("temperature", "top_p", "top_k")):
        raise RunError("generation config: sampling needs temperature, top_p and top_k")


SAMPLE_RULE = "per task: the K canonical items with the lowest sha256(item_id), plus their variants"


def sample_items(items, per_task):
    """Deterministic, level-unbiased pilot sample (items are sorted by level, so 'first K'
    would select only the easiest ones)."""
    picked = set()
    for task in sorted({i["task"] for i in items}):
        canon = [i["item_id"] for i in items if i["task"] == task and i["item_id"] == i["group_id"]]
        picked |= set(sorted(canon, key=sha256_hex)[:per_task])
    return [i for i in items if i["group_id"] in picked]


def build_spec(suite, model_cfg, gen_cfg, split, tasks, variants, batch_size, shards,
               heldout_approval, limit_per_task=None):
    validate_configs(model_cfg, gen_cfg)
    if not (isinstance(batch_size, int) and batch_size >= 1 and isinstance(shards, int) and shards >= 1):
        raise RunError("batch_size and shards must be positive integers")
    if limit_per_task is not None and not (isinstance(limit_per_task, int) and limit_per_task >= 1):
        raise RunError("limit_per_task must be a positive integer")
    if split == "test" and not heldout_approval:
        raise RunError("held-out policy: the test split needs --approve-heldout naming the approval")
    tasks = sorted(tasks) if tasks else suite.tasks
    items = suite.items(split, tasks, variants)
    if limit_per_task is not None:
        items = sample_items(items, limit_per_task)
    plan = [[i["item_id"], item_sha256(i)] for i in items]
    spec = {
        "format": RUN_FORMAT,
        "suite": {"name": suite.name, "sha256": suite.sha256, "split": split, "tasks": tasks,
                  "variants": variants, "n_items": len(items),
                  "item_set_sha256": sha256_hex(canonical_json(plan))},
        "prompt": {"task_prompt_versions": {t: TASKS[t].prompt_version for t in tasks},
                   "chat_format": model_cfg.get("chat_format")},
        "model": model_cfg,
        "generation": gen_cfg,
        "execution": {"batch_size": batch_size, "shards": shards},
        "seed_policy": "per-item seed = derive_seed(generation.seed, item_id, generation.arm)",
        "code": {"generation_code_sha256": code_sha256(GENERATION_CODE)},
        "heldout_approval": heldout_approval,
    }
    if limit_per_task is not None:      # key only when sampling, so B2 run identities are unchanged
        spec["suite"]["sample"] = {"per_task": limit_per_task, "rule": SAMPLE_RULE}
    return spec, items


def config_hash(spec):
    return sha256_hex(canonical_json(spec))


def spec_diff(a, b, prefix=""):
    """Dotted paths at which two JSON-like values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += spec_diff(a.get(k), b.get(k), f"{prefix}{k}.")
        return out
    return [] if canonical_json(a) == canonical_json(b) else [prefix.rstrip(".")]


def item_seed(gen_cfg, item_id):
    return derive_seed(gen_cfg["seed"], item_id, gen_cfg["arm"])


def shard_path(run_dir, shard, shards):
    return os.path.join(run_dir, "generations", f"shard-{shard:02d}-of-{shards:02d}.jsonl")


def all_records(run_dir):
    """Every record of every shard file, plus the shard files that end in a torn line."""
    gdir = os.path.join(run_dir, "generations")
    recs, torn = [], []
    for name in sorted(os.listdir(gdir)) if os.path.isdir(gdir) else []:
        if name.endswith(".jsonl"):
            r, tail = read_records(os.path.join(gdir, name))
            recs += r
            if tail:
                torn.append(name)
    return recs, torn


def _append_event(run_dir, event):
    with open(os.path.join(run_dir, "sessions.jsonl"), "a", encoding="utf-8") as f:
        f.write(canonical_json(event) + "\n")
        f.flush()
        os.fsync(f.fileno())


class ShardLock:
    """Exclusive writer lock (O_EXCL lock file). A lock left by a dead process on this host is
    broken automatically; one from another host needs break_lock=True after checking that job."""

    def __init__(self, path, session, break_lock=False):
        self.path, self.session, self.break_lock = path, session, break_lock
        self.broken = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                with open(self.path) as f:
                    holder = json.loads(f.read() or "{}")
                if self.break_lock or (holder.get("host") == socket.gethostname()
                                       and not _pid_alive(holder.get("pid"))):
                    self.broken = holder
                    os.remove(self.path)
                    continue
                raise RunError(f"shard is locked by {holder}; if that process is gone, "
                               f"rerun with --break-lock")
            with os.fdopen(fd, "w") as f:
                json.dump({"host": socket.gethostname(), "pid": os.getpid(),
                           "session": self.session, "since": now_iso()}, f)
            return self
        raise RunError(f"could not acquire {self.path}")

    def __exit__(self, *exc):
        if os.path.exists(self.path):
            os.remove(self.path)


def _pid_alive(pid):
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _batch_records(batch, gens, exc, spec, session, attempts, plan_sha, where, wall):
    """Turn a backend result (or the exception it raised) into sealed-ready records."""
    if exc is None:
        problem = None
        if not isinstance(gens, list) or len(gens) != len(batch):
            problem = f"returned {len(gens) if isinstance(gens, list) else type(gens).__name__} " \
                      f"results for {len(batch)} requests"
        else:
            for item, g in zip(batch, gens):
                if getattr(g, "item_id", None) != item["item_id"] or g.finish_reason not in FINISH_REASONS \
                        or (g.finish_reason in ("stop", "length") and not isinstance(g.text, str)):
                    problem = f"invalid result for {item['item_id']}: {g!r}"[:300]
                    break
        if problem:
            exc, gens = f"BackendContractViolation: {problem}", None
    out = []
    for n, item in enumerate(batch):
        g = gens[n] if gens else None
        reason = g.finish_reason if g else "error"
        status = {"stop": "completed", "length": "completed", "timeout": "timeout"}.get(reason, "error")
        out.append({
            "v": 1, "item_id": item["item_id"], "item_sha256": plan_sha[item["item_id"]],
            "task": item["task"], "attempt": attempts[item["item_id"]], "status": status,
            "finish_reason": reason, "response": g.text if g else None,
            "error": (g.error if g else None) or (exc if status == "error" else None),
            "n_prompt_tokens": g.n_prompt_tokens if g else None,
            "n_output_tokens": g.n_output_tokens if g else None,
            "seed": item_seed(spec["generation"], item["item_id"]),
            "batch": {"pass": where[0], "index": where[1], "size": len(batch),
                      "wall_s": round(wall, 4)},
            "session": session, "t_end": now_iso(),
        })
        if g is not None and g.meta is not None:
            out[-1]["backend_meta"] = g.meta
    return out


def run(suite_dir, run_dir, model_cfg, gen_cfg, split, tasks=None, variants=True, batch_size=1,
        shards=1, shard=0, max_attempts=3, heldout_approval=None, break_lock=False,
        should_stop=lambda: False, argv=None, log=print, limit_per_task=None):
    """Create or resume a run (one shard). Returns a summary dict; raises RunError on misuse."""
    spec_path = os.path.join(run_dir, "run.json")
    stored = None
    if os.path.exists(spec_path):
        with open(spec_path) as f:
            stored = json.load(f)
    suite = Suite(suite_dir, expected_sha256=stored["spec"]["suite"]["sha256"] if stored else None)
    spec, items = build_spec(suite, model_cfg, gen_cfg, split, tasks, variants, batch_size,
                             shards, heldout_approval, limit_per_task)
    chash = config_hash(spec)
    if not 0 <= shard < shards:
        raise RunError(f"shard {shard} out of range for {shards} shards")
    cls = backend_class(model_cfg["backend"])
    if cls.requires_slurm and not os.environ.get("SLURM_JOB_ID"):
        raise RunError(f"backend {cls.kind} must run inside a Slurm job, not on a login node")

    session = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}-{os.urandom(3).hex()}"
    if stored is None:
        os.makedirs(run_dir, exist_ok=True)
        foreign = [n for n in os.listdir(run_dir) if not n.startswith("run.json")]
        if foreign and not os.path.exists(spec_path):
            raise RunError(f"{run_dir} exists, is not empty and has no run.json")
        # Publish run.json atomically: complete temp file, then link() (fails if it exists).
        tmp = f"{spec_path}.{session}.tmp"
        with open(tmp, "x") as f:
            json.dump({"spec": spec, "config_hash": chash, "created": now_iso(),
                       "created_by_session": session}, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, spec_path)
        except FileExistsError:     # another shard created the run concurrently
            with open(spec_path) as f:
                stored = json.load(f)
        finally:
            os.remove(tmp)
    if stored is not None:
        diff = spec_diff(stored["spec"], spec)
        if diff or stored["config_hash"] != chash:
            raise RunError(f"configuration mismatch with existing run {run_dir}: {diff}")

    plan_sha = {i["item_id"]: item_sha256(i) for i in items}
    mine = [it for n, it in enumerate(items) if n % shards == shard]
    path = shard_path(run_dir, shard, shards)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    summary = {"run_dir": run_dir, "config_hash": chash, "session": session, "shard": shard,
               "planned_in_shard": len(mine), "generated": 0, "interrupted": False}
    with ShardLock(os.path.join(run_dir, "locks", os.path.basename(path) + ".lock"),
                   session, break_lock) as lock:
        _, tail = read_records(path)
        aside = repair_torn_tail(path, tail)
        if aside:
            log(f"repaired torn final line of {path}; bytes kept in {aside}")
        records, _ = all_records(run_dir)
        states = item_states(records, plan_sha)
        start = {"event": "start", "session": session, "t": now_iso(), "config_hash": chash,
                 "shard": shard, "shards": shards, "max_attempts": max_attempts, "argv": argv,
                 "host": host_info(), "git": git_state(),
                 "generation_code_sha256": spec["code"]["generation_code_sha256"],
                 "lock_broken": lock.broken, "torn_tail_moved_to": aside}
        # B3 context additions: this shard's items (backend pre-flight checks) and the static
        # batch size. "items" stays the full planned set (B2 contract).
        try:
            backend = cls(model_cfg, gen_cfg, {"suite": suite, "split": split, "items": items,
                                               "variants": variants, "shard_items": mine,
                                               "batch_size": batch_size})
        except Exception as e:      # noqa: BLE001 - recorded, then reported with its cause
            err = f"{type(e).__name__}: {e}"[:2000]
            _append_event(run_dir, dict(start, hardware=None, backend=None))
            _append_event(run_dir, {"event": "end", "session": session, "t": now_iso(),
                                    "status": "backend_init_failed", "generated": 0,
                                    "terminal": None, "errors_exhausted": None, "error": err})
            raise BackendInitFailed(f"backend initialization failed: {err}") from e
        _append_event(run_dir, dict(start, hardware=backend.hardware(), backend=backend.describe()))
        status = "complete"
        try:
            # Pass 0 visits every static batch; later passes retry items whose last attempt
            # was an infrastructure error, until max_attempts error records exist.
            for pass_ in range(max_attempts):
                if status != "complete":
                    break
                for k in range(0, len(mine), batch_size):
                    if should_stop():
                        status = "stopped"
                        break
                    batch, attempts = [], {}
                    for it in mine[k:k + batch_size]:
                        st = states.get(it["item_id"], {"terminal": None, "errors": []})
                        if st["terminal"] is None and len(st["errors"]) < max_attempts:
                            batch.append(it)
                            attempts[it["item_id"]] = len(st["errors"]) + 1
                    if not batch:
                        continue
                    reqs = [Request(i["item_id"], i["task"], i["prompt"],
                                    item_seed(gen_cfg, i["item_id"]), attempts[i["item_id"]])
                            for i in batch]
                    t0, gens, exc, fatal = time.monotonic(), None, None, None
                    try:
                        gens = backend.generate(reqs)
                    except BackendFatalError as e:
                        exc, fatal = f"{type(e).__name__}: {e}"[:500], e
                    except Exception as e:  # noqa: BLE001 - recorded as an infrastructure error
                        exc = f"{type(e).__name__}: {e}"[:500]
                    recs = _batch_records(batch, gens, exc, spec, session, attempts, plan_sha,
                                          (pass_, k // batch_size), time.monotonic() - t0)
                    append_records(path, recs)
                    if fatal is not None:
                        raise fatal
                    for r in recs:
                        st = states.setdefault(r["item_id"], {"terminal": None, "errors": []})
                        if r["status"] == "error":
                            st["errors"].append(r)
                        else:
                            st["terminal"] = r
                    summary["generated"] += len(recs)
        except KeyboardInterrupt:
            status, summary["interrupted"] = "interrupted", True
        except BackendFatalError as e:
            # Stop instead of burning every remaining item's attempts on a broken device; the
            # unfinished items keep their attempts for a resume in a fresh process.
            status, summary["fatal_error"] = "backend_failed", str(e)[:500]
        finally:
            try:
                backend_stats = backend.stats()
            except Exception as e:  # noqa: BLE001 - statistics must never mask the run outcome
                backend_stats = {"unavailable": f"{type(e).__name__}: {e}"[:200]}
            backend.close()
            terminal = sum(1 for it in mine if states.get(it["item_id"], {}).get("terminal"))
            exhausted = sum(1 for it in mine if not states.get(it["item_id"], {}).get("terminal")
                            and len(states.get(it["item_id"], {}).get("errors", [])) >= max_attempts)
            if status == "complete" and terminal + exhausted < len(mine):
                status = "incomplete"
            elif status == "complete" and exhausted:
                status = "complete_with_errors"
            summary.update(status=status, terminal=terminal, errors_exhausted=exhausted)
            _append_event(run_dir, {"event": "end", "session": session, "t": now_iso(),
                                    "status": status, "generated": summary["generated"],
                                    "terminal": terminal, "errors_exhausted": exhausted,
                                    "backend_stats": backend_stats,
                                    "error": summary.get("fatal_error")})
    return summary


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="ultron_eval.runner", description=__doc__.split("\n")[0])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out")
    ap.add_argument("--resume", metavar="RUN_DIR")
    ap.add_argument("--model")
    ap.add_argument("--gen")
    ap.add_argument("--split", choices=("dev", "test"))
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--no-variants", action="store_true")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit-per-task", type=int, metavar="K",
                    help="pilot sample: K canonical items per task (hash-selected) plus their variants")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--approve-heldout")
    ap.add_argument("--break-lock", action="store_true")
    a = ap.parse_args(argv)
    stop = {"flag": False}

    def on_term(signum, _frame):    # Slurm sends SIGTERM before the time limit: finish the batch
        stop["flag"] = True
        print(f"signal {signum}: stopping after the current batch", file=sys.stderr)
    signal.signal(signal.SIGTERM, on_term)
    try:
        if a.resume:
            with open(os.path.join(a.resume, "run.json")) as f:
                s = json.load(f)["spec"]
            kw = dict(run_dir=a.resume, model_cfg=s["model"], gen_cfg=s["generation"],
                      split=s["suite"]["split"], tasks=s["suite"]["tasks"],
                      variants=s["suite"]["variants"], batch_size=s["execution"]["batch_size"],
                      shards=s["execution"]["shards"], heldout_approval=s["heldout_approval"],
                      limit_per_task=s["suite"].get("sample", {}).get("per_task"))
        else:
            if not (a.out and a.model and a.gen and a.split):
                ap.error("--out, --model, --gen and --split are required unless --resume is given")
            with open(a.model) as f:
                model_cfg = json.load(f)
            with open(a.gen) as f:
                gen_cfg = json.load(f)
            kw = dict(run_dir=a.out, model_cfg=model_cfg, gen_cfg=gen_cfg, split=a.split,
                      tasks=a.tasks, variants=not a.no_variants, batch_size=a.batch_size,
                      shards=a.shards, heldout_approval=a.approve_heldout,
                      limit_per_task=a.limit_per_task)
        summary = run(a.suite, shard=a.shard, max_attempts=a.max_attempts, break_lock=a.break_lock,
                      should_stop=lambda: stop["flag"], argv=argv, **kw)
    except Exception as e:
        from .store import StoreError
        from .suite import SuiteError
        if isinstance(e, BackendInitFailed):
            print(f"error: {e}", file=sys.stderr)
            return EXIT_BACKEND_INIT
        if isinstance(e, (RunError, SuiteError, StoreError, NotImplementedError)):
            print(f"error: {e}", file=sys.stderr)
            return EXIT_CONFIG
        raise
    print(json.dumps(summary, indent=2))
    return EXIT_COMPLETE if summary["status"] == "complete" else EXIT_INCOMPLETE


if __name__ == "__main__":
    sys.exit(main())
