"""Minimal bash-tool agent loop for SWE-bench Pro, adapted to ULTRON (2026-10-18; docs/SWEPRO_AGENT.md).

Style of mini-swe-agent (READ, docs/SWEPRO_AGENT.md section 1): each model call yields exactly one bash command,
the command runs in the instance container, its (truncated) output is fed back, and an explicit ``submit`` action
ends the episode. The harness, not the model, then extracts the patch with a fixed ``git diff`` inside the agent
container. The patch is graded later by ``swebench_pro`` in a FRESH container (the agent container never grades).

Standard library only. Nothing here loads a model, starts a container or touches the network:
  * ``generate(prompt) -> str | GenOut`` and ``execute(cmd) -> (rc, stdout, stderr, timed_out)`` are injected;
  * ``ForcedCloseGenerator`` wires ``generate`` to a ``hf_continue.Continuer``-shaped object (GPU node only) with
    the frozen C4096 forced-close mechanism (CUE ending in ``</think>``) at a per-step budget;
  * ``ApptainerExecutor`` only BUILDS the per-command ``apptainer exec`` argv. It refuses login-node hosts, hosts
    outside a Slurm job, any network other than "none", GPU flags and any bind other than the repo working copy.
    It runs nothing unless a compute-node runner is injected.

Model output is untrusted: it is parsed with a strict format (fail closed), and the only place it reaches is the
argv element passed to ``bash -c`` inside the container. It is never evaluated on the host.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import time
from dataclasses import asdict, dataclass, field, replace

from ..backends.hf_continue import CUE, THINK_CLOSE
from . import swebench as sb
from . import swebench_pro as pro
from .common import BenchError, build_plan

SCHEMA = "verlx-swepro-agent/1"
THINK_OPEN = "<think>"

# ------------------------------------------------------------------------------------------------ configuration


@dataclass(frozen=True)
class AgentConfig:
    """Per-step and per-episode caps. Defaults fit the 32,768-token context of the frozen model config."""
    max_context_tokens: int = 32768        # FROZEN_CONFIG_C4096 context.max_context_tokens
    think_budget: int = 2048               # per step (C4096 uses 10,240 for one-shot items; see the doc)
    answer_budget: int = 768               # per step, after </think>: one short reply with one bash block
    cue_tokens: int = 40                   # upper bound for the CUE (the real tokenizer gives fewer)
    safety_margin: int = 256
    step_reserve_tokens: int = 3500        # room kept for at least the newest (action, observation) pair
    max_steps: int = 30                    # model calls, including malformed ones
    max_format_errors: int = 3             # consecutive malformed replies -> episode ends "format_error"
    max_output_tokens: int = 90_000        # generated tokens over the episode
    max_total_tokens: int = 900_000        # prompt + generated tokens over the episode (prefill cost)
    max_wall_s: float = 3 * 3600.0         # episode wall clock (generation + execution)
    obs_max_chars: int = 6000              # observation shown to the model: head + tail (mini-swe-agent 10,000)
    obs_head_chars: int = 3000
    obs_tail_chars: int = 3000
    max_command_chars: int = 16384
    require_think_close: bool = True       # thinking is on: a reply without </think> is malformed
    autosubmit_on_cap: bool = False        # mini-swe-agent default: a cap ends without a submission
    repo_path: str = "/app"

    def __post_init__(self):
        for k in ("max_context_tokens", "think_budget", "answer_budget", "max_steps", "max_format_errors",
                  "max_output_tokens", "max_total_tokens", "obs_max_chars", "max_command_chars"):
            if not (isinstance(getattr(self, k), int) and getattr(self, k) > 0):
                raise BenchError(f"AgentConfig.{k} must be a positive integer")
        if self.obs_head_chars + self.obs_tail_chars > self.obs_max_chars:
            raise BenchError("obs head + tail must not exceed obs_max_chars")
        if self.prompt_budget < self.step_reserve_tokens + 2048:
            raise BenchError(f"prompt budget {self.prompt_budget} leaves no room for task + history")
        if not re.fullmatch(r"/[A-Za-z0-9_./-]*", self.repo_path) or ".." in self.repo_path.split("/"):
            raise BenchError("bad repo_path")

    @property
    def prompt_budget(self) -> int:
        """Prompt tokens allowed so that prompt + think + CUE + answer fits the context (as the runner checks)."""
        return (self.max_context_tokens - self.think_budget - self.cue_tokens - self.answer_budget
                - self.safety_margin)


def estimate_tokens(text: str) -> int:
    """Conservative CPU-side estimate (UTF-8 bytes / 3, rounded up). The GPU run passes the real tokenizer."""
    return -(-len(text.encode("utf-8")) // 3)


# ------------------------------------------------------------------------------------------------ generation


@dataclass(frozen=True)
class GenOut:
    text: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None       # generated tokens (the injected CUE is not counted)
    finish: str = "stop"                   # "stop" | "length" (answer cut by its budget) | "error"
    forced: bool = False                   # thinking hit its budget and the CUE was injected
    think_tokens: int | None = None
    error: str | None = None
    wall_s: float | None = None


class ForcedCloseGenerator:
    """generate(prompt) on the GPU node with the C4096 mechanism at a per-step budget (hf_continue semantics).

    continuer: object with ``generate(prompt_ids, prefix, budget, eos, seed) -> dict`` (hf_continue.Continuer),
    ``close_id`` and ``cue_ids``. encode(prompt) -> ids must render the single user turn with the frozen chat
    template, thinking on (the HFBackend path). Phase 1 thinks until </think> or think_budget; if the budget is
    hit the frozen CUE (which ends with </think>) is appended; phase 2 answers until a stop id or answer_budget.
    """

    def __init__(self, continuer, encode, decode, stop_ids, *, think_budget: int, answer_budget: int, seed_fn):
        if decode(list(continuer.cue_ids)) != CUE:
            raise BenchError("the continuer's CUE must be the frozen C4096 CUE")
        self.c, self.encode, self.decode, self.stop = continuer, encode, decode, list(stop_ids)
        self.T, self.A, self.seed_fn, self.calls = think_budget, answer_budget, seed_fn, 0

    def __call__(self, prompt: str) -> GenOut:
        self.calls += 1
        step = self.calls
        pids = list(self.encode(prompt))
        t0 = time.monotonic()
        out = self.c.generate(pids, [], self.T, self.stop + [self.c.close_id], self.seed_fn(step, "think"))
        if "error" in out:
            return GenOut("", len(pids), 0, "error", error=str(out["error"])[:600])
        seq, gen, forced = list(out["new"]), len(out["new"]), False
        think_tokens = len(seq)
        if out["hit"] is not None and out["hit"] != self.c.close_id:      # stopped inside thinking
            return GenOut(self.decode(seq[:-1]), len(pids), gen, "stop", False, think_tokens,
                          wall_s=round(time.monotonic() - t0, 3))
        if out["hit"] is None:                                             # budget hit: force the close
            seq += list(self.c.cue_ids)
            forced = True
        ans = self.c.generate(pids, seq, self.A, self.stop, self.seed_fn(step, "answer"))
        if "error" in ans:
            return GenOut("", len(pids), gen, "error", forced, think_tokens, error=str(ans["error"])[:600])
        seq += list(ans["new"])
        gen += len(ans["new"])
        finish = "stop" if ans["hit"] is not None else "length"
        # The terminating stop token is counted as generated but is not part of the reply text, as in ULTRON-Core's
        # split_continuation. Pilot r1 (job <job-id>) decoded it into the text ("```<|im_end|>"), so the strict parser
        # refused three valid replies (docs/SWEPRO_QUALIFICATION.md §15).
        text_ids = seq[:-1] if ans["hit"] is not None and seq and seq[-1] == ans["hit"] else seq
        return GenOut(self.decode(text_ids), len(pids), gen, finish, forced, think_tokens,
                      wall_s=round(time.monotonic() - t0, 3))


# ------------------------------------------------------------------------------------------------ action parsing

BASH_BLOCK = re.compile(r"^```bash[ \t]*\n(.*?)\n```[ \t]*$", re.S | re.M)
ANY_FENCE = re.compile(r"^[ \t]*```", re.M)


@dataclass(frozen=True)
class Action:
    kind: str                  # "command" | "submit" | "malformed"
    command: str | None = None
    error: str | None = None


def parse_action(text: str, *, finish: str = "stop", cfg: AgentConfig = AgentConfig()) -> Action:
    """Strict: the reply after </think> holds exactly one ```bash block and no other fence. Fails closed."""
    if not isinstance(text, str):
        return Action("malformed", error="non_text_output")
    if finish == "length":
        return Action("malformed", error="answer_truncated")
    text = text.replace("\r\n", "\n")
    if THINK_CLOSE in text:
        answer = text.rsplit(THINK_CLOSE, 1)[1]
    elif cfg.require_think_close:
        return Action("malformed", error="thinking_not_closed")
    else:
        answer = text
    if THINK_OPEN in answer:
        return Action("malformed", error="think_tag_in_answer")
    blocks = BASH_BLOCK.findall(answer)
    fences = len(ANY_FENCE.findall(answer))
    if not blocks:
        return Action("malformed", error="no_bash_block")
    if len(blocks) > 1:
        return Action("malformed", error="multiple_bash_blocks")
    if fences != 2:
        return Action("malformed", error="extra_code_fence")
    cmd = blocks[0].strip("\n")
    if not cmd.strip():
        return Action("malformed", error="empty_command")
    if "\x00" in cmd:
        return Action("malformed", error="nul_in_command")
    if len(cmd) > cfg.max_command_chars:
        return Action("malformed", error="command_too_long")
    if cmd.strip() == "submit":
        return Action("submit", command="submit")
    return Action("command", command=cmd)


# ------------------------------------------------------------------------------------------------ context


SYSTEM_RULES = """You are an autonomous software engineer working in a shell inside a sandboxed copy of a repository.
There is no network. Each reply you write must contain EXACTLY ONE fenced block of the form

```bash
<one shell command or a short script>
```

and no other fenced block. The command runs with `bash -c` in {repo}, in a NEW shell each time: `cd`, variables
and background processes do not persist between steps, but file changes do. Each command has a time limit and
long output is shortened. Do not run interactive programs (editors, pagers, `python` without a script).
Edit files with tools such as `sed`, `python3 - <<'EOF' ... EOF` or `cat > file <<'EOF' ... EOF`.

Work step by step: explore the code, reproduce the issue, edit the source, check your change. Do not modify or
add test files unless the task requires it; remove any scratch files you created. When you are done, reply with a
block that contains only the single word

```bash
submit
```

The harness then records `git diff` of the repository against the base commit as your patch. A reply that does
not follow this format is not executed and counts as a step."""


def neutralise(text: str) -> str:
    """Untrusted text (task, commands, observations) must not carry chat-template control strings into the prompt."""
    return (text.replace("<|", "<​|").replace(THINK_OPEN, "<​think>")
            .replace(THINK_CLOSE, "<​/think>").replace("\x00", "\\0"))


def task_text(inst: dict, repo: str = "/app") -> str:
    v = pro.contestant_view(inst)
    parts = [sb.PREAMBLE.format(path=repo, commit=v["base_commit"]), "", f"REPOSITORY {v['repo']}", "",
             "ISSUE", v["problem_statement"].strip()]
    for title in ("requirements", "interface"):
        body = v.get(title) or ""
        if body.strip():
            parts += ["", title.upper(), body.strip()]
    return neutralise("\n".join(parts))


def truncate_observation(text: str, cfg: AgentConfig) -> tuple[str, bool]:
    if len(text) <= cfg.obs_max_chars:
        return text, False
    cut = len(text) - cfg.obs_head_chars - cfg.obs_tail_chars
    return (text[:cfg.obs_head_chars] + f"\n[... {cut} characters omitted; narrow your command ...]\n"
            + text[-cfg.obs_tail_chars:]), True


def render_observation(rc, stdout: str, stderr: str, timed_out: bool, cfg: AgentConfig) -> tuple[str, bool]:
    body = f"exit_code={rc} timed_out={str(bool(timed_out)).lower()}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    shown, cut = truncate_observation(body, cfg)
    return neutralise(shown), cut


def render_step(entry: dict) -> str:
    head = f"STEP {entry['step']}"
    if entry["kind"] == "malformed":
        return f"{head}\nFORMAT ERROR ({entry['error']}): nothing was executed. Reply with exactly one ```bash block."
    return f"{head}\nACTION:\n```bash\n{neutralise(entry['command'])}\n```\nOBSERVATION:\n{entry['observation']}"


FOOTER = "Write your next reply now: reason briefly, then exactly one ```bash block."


class ContextBuilder:
    """Fixed head (rules + task) always kept; the newest steps that fit the prompt budget; older ones elided."""

    def __init__(self, cfg: AgentConfig, task: str, count_tokens=estimate_tokens):
        self.cfg, self.count = cfg, count_tokens
        self.head = SYSTEM_RULES.format(repo=cfg.repo_path) + "\n\nTASK\n" + task + "\n\nHISTORY"
        self.fixed_tokens = self.count(self.head + "\n\n" + FOOTER) + 32
        self.rendered: list[tuple[str, int]] = []

    def head_fits(self) -> bool:
        return self.fixed_tokens + self.cfg.step_reserve_tokens <= self.cfg.prompt_budget

    def add(self, entry: dict) -> None:
        s = render_step(entry)
        self.rendered.append((s, self.count(s) + 2))

    def build(self) -> tuple[str, dict]:
        room = self.cfg.prompt_budget - self.fixed_tokens
        keep = []
        for s, n in reversed(self.rendered):
            if n > room:
                break
            keep.append(s)
            room -= n
        keep.reverse()
        omitted = len(self.rendered) - len(keep)
        parts = [self.head]
        if not self.rendered:
            parts.append("(no steps yet)")
        if omitted:
            parts.append(f"[{omitted} earlier step(s) omitted to fit the context window]")
        parts += keep
        parts.append(FOOTER)
        prompt = "\n\n".join(parts)
        return prompt, {"steps_in_context": len(keep), "steps_omitted": omitted,
                        "prompt_tokens_est": self.count(prompt)}


# ------------------------------------------------------------------------------------------------ patch


EXCLUDE = ("':(exclude)*.pyc'", "':(exclude)*__pycache__*'")


def diff_command(repo: str, base_commit: str) -> str:
    """Fixed by the harness (never by the model): stage everything, diff against the base commit."""
    if not pro.SHA_RE.fullmatch(base_commit):
        raise BenchError("base_commit is not a 40-hex commit")
    g = "git -c core.hooksPath=/dev/null -c core.quotepath=off -c diff.noprefix=false -c color.ui=false"
    return (f"cd {repo} && {g} add -A -- . {' '.join(EXCLUDE)} && "
            f"{g} --no-pager diff --cached --no-color --no-ext-diff --no-textconv {base_commit} -- . "
            f"{' '.join(EXCLUDE)}")


def validate_patch(text: str):
    """(patch | None, status, flags). Empty -> no patch. Paths are checked like swebench.extract_patch."""
    if not text.strip():
        return None, "submitted_no_patch", ("empty_diff",)
    if len(text.encode()) > sb.MAX_PATCH_BYTES:
        return None, "patch_refused", ("patch_too_large",)
    if not text.startswith("diff --git "):
        return None, "patch_refused", ("not_a_git_diff",)
    paths = [p for m in sb.DIFF_PATH.finditer(text) for p in m.groups() if p and p != "/dev/null"]
    if not paths:
        return None, "patch_refused", ("not_a_git_diff",)
    for p in paths:
        if p.startswith("/") or ".." in p.split("/") or p == ".git" or p.startswith(".git/"):
            return None, "patch_refused", ("patch_path_refused",)
    if "\nBinary files " in text or text.startswith("Binary files "):
        return None, "patch_refused", ("binary_change",)
    return (text if text.endswith("\n") else text + "\n"), "submitted", ()


# ------------------------------------------------------------------------------------------------ trajectory


class Trajectory:
    """JSON-lines log: one "start", one "step" per model call, one "end". Flushed per line."""

    def __init__(self, path=None):
        self.path, self.records = path, []
        if path is not None and os.path.exists(path):
            raise BenchError(f"trajectory {path} exists; never overwritten")

    def write(self, rec: dict) -> None:
        rec = {"schema": SCHEMA, **rec}
        self.records.append(rec)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
                f.flush()


START_KEYS = {"schema", "type", "instance_id", "config", "task_sha256", "started_unix"}
STEP_KEYS = {"schema", "type", "step", "prompt_sha256", "prompt_tokens", "steps_in_context", "steps_omitted",
             "output_text", "output_tokens", "think_tokens", "forced", "finish", "gen_wall_s", "action",
             "parse_error", "command", "command_sha256", "exit_code", "timed_out", "stdout_bytes", "stderr_bytes",
             "obs_chars", "obs_truncated", "exec_wall_s", "cum_output_tokens", "cum_total_tokens", "elapsed_s",
             "consecutive_format_errors"}
END_KEYS = {"schema", "type", "instance_id", "status", "terminal", "infra", "flags", "n_steps", "patch_sha256",
            "patch_bytes", "cum_output_tokens", "cum_total_tokens", "elapsed_s"}


def check_trajectory(records: list) -> None:
    """Schema check used by tests and by the pilot's post-run audit."""
    if not records or records[0].get("type") != "start" or records[-1].get("type") != "end":
        raise BenchError("trajectory must start with 'start' and end with 'end'")
    want = {"start": START_KEYS, "step": STEP_KEYS, "end": END_KEYS}
    for i, r in enumerate(records):
        t = r.get("type")
        if t not in want or set(r) != want[t] or r.get("schema") != SCHEMA:
            raise BenchError(f"record {i} ({t}) keys {sorted(set(r) ^ want.get(t, set()))} differ from the schema")
        if t == "step" and r["step"] != i:
            raise BenchError(f"record {i}: step numbering")


# ------------------------------------------------------------------------------------------------ loop

# Episode status -> schema terminal before grading. Only "submitted" goes on to the grader.
TERMINAL = {"submitted": None, "submitted_no_patch": "failure", "patch_refused": "malformed",
            "step_cap": "truncation", "token_cap": "truncation", "wall_cap": "timeout",
            "format_error": "malformed", "generation_error": "infra_error", "executor_error": "infra_error",
            "patch_extraction_failed": "infra_error", "prompt_too_long": "not_run"}
INFRA = {"generation_error", "executor_error", "patch_extraction_failed"}


@dataclass
class AgentResult:
    instance_id: str
    status: str
    patch: str | None
    n_steps: int
    flags: tuple = ()
    totals: dict = field(default_factory=dict)

    @property
    def terminal(self):
        return TERMINAL[self.status]

    @property
    def infra(self) -> bool:
        return self.status in INFRA

    def patch_record(self, prefix: str):
        """Official gather_patches.py record, or None when there is nothing to grade."""
        if self.status != "submitted" or not self.patch:
            return None
        return {"instance_id": self.instance_id, "patch": self.patch, "prefix": prefix}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()


def _as_genout(g, prompt: str, count) -> GenOut:
    if isinstance(g, GenOut):
        return replace(g, prompt_tokens=count(prompt) if g.prompt_tokens is None else g.prompt_tokens,
                       output_tokens=count(g.text) if g.output_tokens is None else g.output_tokens)
    if isinstance(g, str):
        return GenOut(g, count(prompt), count(g))
    return GenOut("", count(prompt), 0, "error", error=f"generate returned {type(g).__name__}")


def run_agent(inst: dict, generate, execute, *, cfg: AgentConfig = AgentConfig(), trajectory: Trajectory | None = None,
              count_tokens=estimate_tokens, clock=time.monotonic, wallclock=time.time) -> AgentResult:
    """One SWE-bench Pro episode. generate(prompt) -> str | GenOut; execute(cmd) -> (rc, stdout, stderr, timed_out)."""
    iid = inst["instance_id"]
    traj = trajectory if trajectory is not None else Trajectory()
    task = task_text(inst, cfg.repo_path)
    ctx = ContextBuilder(cfg, task, count_tokens)
    traj.write({"type": "start", "instance_id": iid, "config": asdict(cfg), "task_sha256": _sha(task),
                "started_unix": round(wallclock(), 3)})
    t0 = clock()
    st = {"out": 0, "total": 0, "steps": 0, "fmt": 0}

    def finish(status, patch=None, flags=()):
        elapsed = round(clock() - t0, 3)
        traj.write({"type": "end", "instance_id": iid, "status": status, "terminal": TERMINAL[status],
                    "infra": status in INFRA, "flags": list(flags), "n_steps": st["steps"],
                    "patch_sha256": _sha(patch) if patch else None,
                    "patch_bytes": len(patch.encode()) if patch else 0, "cum_output_tokens": st["out"],
                    "cum_total_tokens": st["total"], "elapsed_s": elapsed})
        return AgentResult(iid, status, patch, st["steps"], tuple(flags),
                           {"output_tokens": st["out"], "total_tokens": st["total"], "elapsed_s": elapsed})

    def run_cmd(cmd):
        try:
            res = execute(cmd)
            rc, out, err, to = res
            if not (isinstance(out, str) and isinstance(err, str)):
                raise TypeError("execute must return text")
        except Exception as e:  # noqa: BLE001 - an executor fault is infra, never a model failure
            return None, f"{type(e).__name__}: {e}"[:300]
        return (rc, out, err, bool(to)), None

    def submit(flags=()):
        res, err = run_cmd(diff_command(cfg.repo_path, inst["base_commit"]))
        if err:
            return finish("patch_extraction_failed", flags=tuple(flags) + ("executor_fault",))
        if res[3] or res[0] != 0:
            why = "diff_timeout" if res[3] else f"diff_rc_{res[0]}"
            return finish("patch_extraction_failed", flags=tuple(flags) + (why,))
        patch, status, pflags = validate_patch(res[1])
        return finish(status, patch, tuple(flags) + pflags)

    if not ctx.head_fits():
        return finish("prompt_too_long", flags=(f"fixed_tokens_{ctx.fixed_tokens}",))
    while True:
        cap = None
        if st["steps"] >= cfg.max_steps:
            cap = "step_cap"
        elif st["out"] >= cfg.max_output_tokens or st["total"] >= cfg.max_total_tokens:
            cap = "token_cap"
        elif clock() - t0 >= cfg.max_wall_s:
            cap = "wall_cap"
        if cap:
            return submit(flags=(cap, "autosubmit")) if cfg.autosubmit_on_cap else finish(cap)
        prompt, window = ctx.build()
        g0 = clock()
        try:
            g = _as_genout(generate(prompt), prompt, count_tokens)
        except Exception as e:  # noqa: BLE001
            g = GenOut("", count_tokens(prompt), 0, "error", error=f"{type(e).__name__}: {e}"[:600])
        gen_wall = round(clock() - g0, 3)
        st["steps"] += 1
        st["out"] += g.output_tokens
        st["total"] += g.prompt_tokens + g.output_tokens
        step = st["steps"]
        rec = {"type": "step", "step": step, "prompt_sha256": _sha(prompt), "prompt_tokens": g.prompt_tokens,
               "steps_in_context": window["steps_in_context"], "steps_omitted": window["steps_omitted"],
               "output_text": g.text, "output_tokens": g.output_tokens, "think_tokens": g.think_tokens,
               "forced": g.forced, "finish": g.finish, "gen_wall_s": gen_wall, "action": None, "parse_error": None,
               "command": None, "command_sha256": None, "exit_code": None, "timed_out": None, "stdout_bytes": None,
               "stderr_bytes": None, "obs_chars": None, "obs_truncated": None, "exec_wall_s": None}

        def log():
            rec.update(cum_output_tokens=st["out"], cum_total_tokens=st["total"],
                       elapsed_s=round(clock() - t0, 3), consecutive_format_errors=st["fmt"])
            traj.write(rec)

        if g.finish == "error":
            rec.update(action="error", parse_error=g.error)
            log()
            return finish("generation_error", flags=((g.error or "")[:80],))
        act = parse_action(g.text, finish=g.finish, cfg=cfg)
        rec["action"] = act.kind
        if act.kind == "malformed":
            st["fmt"] += 1
            rec["parse_error"] = act.error
            log()
            ctx.add({"step": step, "kind": "malformed", "error": act.error})
            if st["fmt"] >= cfg.max_format_errors:
                return finish("format_error", flags=(act.error,))
            continue
        st["fmt"] = 0
        rec.update(command=act.command, command_sha256=_sha(act.command))
        if act.kind == "submit":
            log()
            return submit()
        e0 = clock()
        res, err = run_cmd(act.command)
        rec["exec_wall_s"] = round(clock() - e0, 3)
        if err:
            log()
            return finish("executor_error", flags=(err[:80],))
        rc, out, errtxt, to = res
        obs, cut = render_observation(rc, out, errtxt, to, cfg)
        rec.update(exit_code=rc, timed_out=to, stdout_bytes=len(out.encode("utf-8", "replace")),
                   stderr_bytes=len(errtxt.encode("utf-8", "replace")), obs_chars=len(obs), obs_truncated=cut)
        log()
        ctx.add({"step": step, "kind": "command", "command": act.command, "observation": obs})


# ------------------------------------------------------------------------------------------------ executor

LOGIN_PATTERNS = (r"^login", r"(^|[.-])login[-0-9]*(\.|$)", r"^turing(\.|$)", r"(^|\.)head(node)?[-0-9]*(\.|$)")


class ApptainerExecutor:
    """Builds ``apptainer exec`` argv for one agent command on a Turing COMPUTE node. Runs nothing by itself.

    Every command is a new container process on the same per-run writable ext3 overlay, so file edits persist
    while shell state does not (as in mini-swe-agent's subprocess-per-action environment).
    """

    def __init__(self, inst: dict, *, image: str, sif_dir: str, run_dir: str, repo: str = "/app",
                 cmd_timeout_s: float = 120.0, max_output_bytes: int = 2 << 20, network: str = "none",
                 repo_bind: str | None = None, tmp_bind: str | None = None, home_bind: str | None = None,
                 hostname: str | None = None,
                 environ: dict | None = None,
                 require_slurm: bool = True, runner=None, login_patterns=LOGIN_PATTERNS):
        if network != "none":
            raise BenchError("agent commands run with network none only")
        if not run_dir.startswith("/") or ".." in run_dir.split("/"):
            raise BenchError("run_dir must be an absolute path")
        if not (0 < cmd_timeout_s <= 1800) or not (0 < max_output_bytes <= 8 << 20):
            raise BenchError("bad per-command timeout or output cap")
        self.inst, self.image, self.sif_dir, self.run_dir, self.repo = inst, image, sif_dir, run_dir, repo
        self.cmd_timeout_s, self.max_output_bytes, self.network = float(cmd_timeout_s), int(max_output_bytes), network
        self.repo_bind, self.tmp_bind, self.home_bind, self.runner = repo_bind, tmp_bind, home_bind, runner
        self.hostname = hostname if hostname is not None else socket.gethostname()
        self.environ = environ if environ is not None else dict(os.environ)
        self.require_slurm, self.login_patterns = require_slurm, tuple(login_patterns)
        self.overlay = f"{run_dir.rstrip('/')}/agent-overlay.img"
        # Apptainer overrides --env HOME under --no-home (MEASURED job <job-id>), so HOME is set by /usr/bin/env
        # inside the container; the official images run as root with HOME=/root.
        self.home = "/root"

    def check_host(self) -> None:
        h = (self.hostname or "").strip().lower()
        if not h:
            raise BenchError("unknown hostname: refusing (could be a login node)")
        for p in self.login_patterns:
            if re.search(p, h):
                raise BenchError(f"refusing to run agent commands on login-node host {h!r}")
        if self.require_slurm and not self.environ.get("SLURM_JOB_ID"):
            raise BenchError("refusing to run agent commands outside a Slurm job")

    def overlay_create_argv(self, size_mb: int = 4096, mke2fs_config: str = "/etc/mke2fs.conf") -> list:
        """`apptainer overlay create` with MKE2FS_CONFIG set: on Turing compute nodes the spack mkfs.ext3 on PATH
        cannot find its own mke2fs.conf and the create fails (MEASURED jobs <job-id>/<job-id>,
        docs/SWEPRO_QUALIFICATION.md)."""
        self.check_host()
        if not mke2fs_config.startswith("/") or "\x00" in mke2fs_config:
            raise BenchError("mke2fs_config must be an absolute path")
        return ["env", f"MKE2FS_CONFIG={mke2fs_config}", "apptainer", "overlay", "create", "--size", str(int(size_mb)),
                self.overlay]

    def argv(self, cmd: str) -> list:
        self.check_host()
        if self.network != "none":
            raise BenchError("network must be none")
        if not isinstance(cmd, str) or "\x00" in cmd:
            raise BenchError("command must be text without NUL")
        mounts = [(self.repo_bind, self.repo, "rw")] if self.repo_bind else []
        if self.tmp_bind:
            mounts.append((self.tmp_bind, "/tmp", "rw"))
        if self.home_bind:
            mounts.append((self.home_bind, self.home, "rw"))
        p = build_plan(benchmark=pro.BENCH, instance_id=self.inst["instance_id"], phase="agent", image=self.image,
                       sif_dir=self.sif_dir, overlay=self.overlay, workdir=self.repo,
                       inner_argv=["/usr/bin/env", f"HOME={self.home}", "TMPDIR=/tmp", "/bin/bash", "--noprofile", "--norc",
                                   "-c", cmd],
                       mounts=mounts,
                       timeout_s=self.cmd_timeout_s, env={"PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb"})
        argv = list(p.argv)
        self._audit(argv, p)
        return argv

    def _audit(self, argv: list, p) -> None:
        """Belt and braces on the finished argv: network none, overlay, no GPU, only the repo bind."""
        pairs = list(zip(argv, argv[1:]))
        if ("--network", "none") not in pairs or p.network != "none":
            raise BenchError("argv lacks --network none")
        if "--nv" in argv or "--writable-tmpfs" in argv or ("--overlay", self.overlay) not in pairs:
            raise BenchError("argv must use the per-run overlay and no GPU")
        binds = [b for a, b in pairs if a in ("--bind", "-B", "--mount")]
        allowed = [f"{self.repo_bind}:{self.repo}:rw"] if self.repo_bind else []
        if self.tmp_bind:
            allowed.append(f"{self.tmp_bind}:/tmp:rw")
        if self.home_bind:
            allowed.append(f"{self.home_bind}:{self.home}:rw")
        if binds != allowed:
            raise BenchError(f"unexpected binds {binds}")
        if argv[-2] != "-c" or argv[-9] != p.sif or argv[-8:-4] != ["/usr/bin/env", f"HOME={self.home}", "TMPDIR=/tmp",
                                                                    "/bin/bash"]:
            raise BenchError("argv shape changed")

    def execute(self, cmd: str):
        argv = self.argv(cmd)
        if self.runner is None:
            raise BenchError("no compute-node runner injected: ApptainerExecutor only builds argv here")
        return self.runner(argv, self.cmd_timeout_s, self.max_output_bytes)


def scripted_patch_replies(patch: str, *, chunk_chars: int = 12000, probe_cmds=("pwd && git status --short | head -20 && git log --oneline -1", "ls | head -50")) -> list:
    """Replies of a SCRIPTED, non-model episode (infrastructure qualification only): read-only probes, the patch
    written through base64 chunks (each command stays under max_command_chars), `git apply`, then submit. Every
    reply has the exact shape a model reply must have, so it goes through parse_action like any other."""
    import base64
    if not isinstance(patch, str) or not patch.strip():
        raise BenchError("scripted episode needs a non-empty patch")
    if not (1000 <= chunk_chars <= 15000):
        raise BenchError("chunk_chars out of range")
    b64 = base64.b64encode(patch.encode()).decode()
    cmds = list(probe_cmds) + ["rm -f /tmp/verlx_patch.b64"]
    cmds += [f"printf '%s' '{b64[i:i + chunk_chars]}' >> /tmp/verlx_patch.b64" for i in range(0, len(b64), chunk_chars)]
    cmds += ["base64 -d /tmp/verlx_patch.b64 > /tmp/verlx_patch.diff && git apply --verbose /tmp/verlx_patch.diff "
             "&& rm -f /tmp/verlx_patch.b64 /tmp/verlx_patch.diff && git status --short | head -40", "submit"]
    return [f"<think>scripted qualification step {i + 1}</think>\n```bash\n{c}\n```" for i, c in enumerate(cmds)]


__all__ = ["AgentConfig", "GenOut", "ForcedCloseGenerator", "Action", "parse_action", "ContextBuilder",
           "task_text", "truncate_observation", "diff_command", "validate_patch", "Trajectory", "check_trajectory",
           "AgentResult", "run_agent", "ApptainerExecutor", "scripted_patch_replies", "estimate_tokens", "neutralise", "SCHEMA"]
