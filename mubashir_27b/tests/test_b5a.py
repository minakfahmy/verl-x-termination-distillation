"""B5A experiment machinery on CPU: probe padding, the frozen manifest, the acceptance summary, and
an end-to-end dry run of slurm/b5a_gpu.sbatch (stub nvidia-smi / timeout / probe, fake model,
fake B4 references) through every memory-gate branch, the walltime guard and the refusals."""
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import unittest
from unittest import mock

from ultron_eval import runner

from .fixtures import REPO, load_cfg, mini_suite, tmpdir
from .test_hf_backend import MockRuntime, backend, gen_n

sys.path.insert(0, os.path.join(REPO, "tools"))
try:
    import b5a_report
    import hf_probe
finally:
    sys.path.pop(0)

GIB = 2 ** 30


class TestProbePadding(unittest.TestCase):
    def test_pad_left_to_widens_with_masked_pads_and_never_shrinks(self):
        ids, mask, w = hf_probe.pad_left_to([[5, 6], [7, 8]], [[1, 1], [0, 1]], 5, 0)
        self.assertEqual((ids, mask, w), ([[0, 0, 0, 5, 6], [0, 0, 0, 7, 8]], [[0, 0, 0, 1, 1], [0, 0, 0, 0, 1]], 5))
        self.assertEqual(hf_probe.pad_left_to([[1]], [[1]], None, 0)[2], 1)
        with self.assertRaises(ValueError):
            hf_probe.pad_left_to([[1, 2, 3]], [[1, 1, 1]], 2, 0)

    def test_probe_runs_forced_length_at_the_padded_width(self):
        rt = MockRuntime(lambda p, s, seed: ("length", ""))
        b = backend(gen_n(), rt)
        prompt = tuple(rt.tok.encode("<|im_start|>user\nQ<|im_end|>\n"))
        rows = hf_probe.probe(b, [prompt], [8], 32, log=lambda *_: None, pad_to=64)
        self.assertEqual((rows[0]["padded_prompt_len"], rows[0]["output_tokens"]), (64, 8 * 32))
        call = rt.calls[0]
        self.assertEqual(len(call["ids"][0]), 64)
        self.assertEqual(sum(call["mask"][0]), len(prompt))       # only real tokens are attended
        self.assertEqual(call["settings"]["min_new_tokens"], 32)

    def test_pad_shorter_than_prompt_is_refused_before_generating(self):
        rt = MockRuntime(lambda p, s, seed: ("length", ""))
        with self.assertRaises(ValueError):
            hf_probe.probe(backend(gen_n(), rt), [tuple(range(300000, 300010))], [2], 4,
                           log=lambda *_: None, pad_to=5)
        self.assertEqual(rt.calls, [])

    def test_determinism_flags_never_raise(self):
        flags = hf_probe.determinism_flags()
        self.assertTrue(flags is None or "deterministic_algorithms" in flags)


def make_run(out, gen, per_task, batch_size, model="fake-oracle70"):
    with mock.patch("sys.stdout"):
        s = runner.run(mini_suite(), out, load_cfg("models", model), gen, "dev", variants=False,
                       batch_size=batch_size, limit_per_task=per_task, log=lambda *_: None)
    assert s["status"] in ("complete", "complete_with_errors"), s
    return out


def fake_b4(root):
    os.makedirs(root)
    make_run(os.path.join(root, "n-bs1"), load_cfg("gen", "N"), 2, 1)
    make_run(os.path.join(root, "n-bs4"), load_cfg("gen", "N"), 2, 4)
    make_run(os.path.join(root, "t-bs1"), load_cfg("gen", "T"), 1, 1)
    return root


class TestReport(unittest.TestCase):
    def test_init_freezes_the_plan(self):
        out = tmpdir()
        refs = fake_b4(os.path.join(tmpdir(), "b4"))
        sb = os.path.join(REPO, "slurm", "b5a_gpu.sbatch")
        plan = b5a_report.init(out, sb, [os.path.join(REPO, "configs/gen/N-v2.json")], [f"n-bs1={refs}/n-bs1"])
        self.assertEqual(set(plan["criteria"]), set(b5a_report.CRITERIA))
        self.assertEqual(plan["files"][sb], hashlib.sha256(open(sb, "rb").read()).hexdigest())
        self.assertIn("config_hash", plan["references"]["n-bs1"])
        with self.assertRaises(FileExistsError):
            b5a_report.init(out, sb, [], [])

    def test_finish_on_an_empty_job_marks_everything_not_run(self):
        out = tmpdir()
        res = b5a_report.finish(out)
        self.assertTrue(all(v["verdict"] == "NOT_RUN" for v in res["criteria"].values()), res["criteria"])

    def test_repeat_verdicts(self):
        def rep(exact, not_comparable=None):
            return {"kind": "same-config", "exact_repeat": exact, "first_divergence_tokens": [],
                    "agreement": {"token_identical": {"agree": 7, "n": 8}},
                    "items": {"rebatched": [], "not_comparable": not_comparable or {}, "censored": []}}
        v = b5a_report._repeat_verdict
        self.assertEqual(v(rep(True), "x")["verdict"], "PASS")
        self.assertEqual(v(rep(False), "x")["verdict"], "FAIL")
        self.assertEqual(v(rep(None), "x")["verdict"], "INCONCLUSIVE")
        self.assertEqual(v(rep(True, {"i": "missing terminal record in B"}), "x")["verdict"], "INCONCLUSIVE")
        self.assertEqual(v(None, "x")["verdict"], "NOT_RUN")

    def test_gate_constants_match_the_job_script(self):
        text = open(os.path.join(REPO, "slurm", "b5a_gpu.sbatch")).read()
        g = b5a_report.GATE
        self.assertIn(f"--new-tokens {g['new_tokens']} --min-padded-len {g['min_padded_len']} "
                      f"--margin-gib {g['margin_gib']} --nontorch-gib {g['nontorch_gib']}", text)
        self.assertIn(f"--pad-to {g['min_padded_len']}", text)
        self.assertEqual(json.load(open(os.path.join(REPO, "configs/gen/N-v2.json")))["max_new_tokens"],
                         g["new_tokens"])


# ------------------------------------------------------------------ end-to-end dry run of the job

PY_WRAPPER = '''#!{python}
"""Dry-run stand-in for the GPU venv python: hf_probe writes a synthetic probe (per FAKE_PROBE_<bs>),
everything else (the runner with the fake backend) runs for real."""
import json, os, sys
argv = sys.argv[1:]
if "tools/hf_probe.py" in argv:
    out = argv[argv.index("--out") + 1]
    bs = int(argv[argv.index("--batch-sizes") + 1])
    new = int(argv[argv.index("--new-tokens") + 1])
    pad = int(argv[argv.index("--pad-to") + 1])
    mode = os.environ.get("FAKE_PROBE_%d" % bs, "pass")
    if mode == "crash":
        sys.exit(137)
    gib = 2 ** 30
    row = {{"batch_size": bs, "padded_prompt_len": pad}}
    if mode == "oom":
        row.update(error_kind="oom", error="OutOfMemoryError: CUDA out of memory (simulated)")
    else:
        reserved = int((22.6 if mode == "tight" else 20.9) * gib)
        row.update(new_tokens_per_row=new, output_tokens=bs * new, wall_s=1.0, output_tokens_per_s=1.0,
                   peak_allocated_bytes=reserved - 400 * 2 ** 20, peak_reserved_bytes=reserved,
                   total_bytes=25338052608)
    with open(out, "x") as f:
        json.dump({{"format": "ultron-hf-probe-1", "sweep": [row],
                   "backend": {{"load": {{"allocated_after_load_bytes": 17653780480}}}}}}, f)
    sys.exit(0)
os.execv(sys.executable, [sys.executable] + argv)
'''

TIMEOUT_STUB = '''#!{python}
"""GNU timeout stand-in: timeout --signal=TERM --kill-after=G BUDGET cmd..."""
import subprocess, sys
a = sys.argv[1:]
while a[0].startswith("--"):
    a = a[1:]
budget = a[0]
secs = int(budget[:-1]) * (60 if budget.endswith("m") else 1) if budget[-1] in "ms" else int(budget)
try:
    sys.exit(subprocess.run(a[1:], timeout=secs).returncode)
except subprocess.TimeoutExpired:
    sys.exit(124)
'''

NVSMI_STUB = '''#!/bin/sh
echo "name, memory.total [MiB], memory.used [MiB], driver_version"
echo "Dry Run GPU, 24576 MiB, 0 MiB, 0.0"
'''


def _exe(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o755)


def deploy_copy():
    """A git-archive-like copy of the working tree (no .git, no runs/data items) plus a fake model
    whose upstream tree lists 32 small files, so the real integrity gate runs unchanged."""
    root = tmpdir()
    code = os.path.join(root, "code")
    shutil.copytree(REPO, code, ignore=shutil.ignore_patterns(".git", "runs", "items", "raw", "__pycache__"))
    for r, ds, fs in os.walk(code):     # Turing deploys are read-only (chmod a-w); the copy must not be
        for n in ds + fs:
            os.chmod(os.path.join(r, n), os.stat(os.path.join(r, n)).st_mode | stat.S_IWUSR)
    os.chmod(code, os.stat(code).st_mode | stat.S_IWUSR)
    with open(os.path.join(code, "DEPLOYED_COMMIT"), "w") as f:
        f.write("dryrun0000000000000000000000000000000000\n")
    # The B5A script is pinned to the B4 generation code; later milestones changed that code, so the
    # throwaway copy pins the CURRENT hash to exercise the control flow (the drift refusal is tested
    # separately by modifying runner.py in the copy).
    from ultron_eval.provenance import GENERATION_CODE, code_sha256
    sb = os.path.join(code, "slurm", "b5a_gpu.sbatch")
    with open(sb) as f:
        text = f.read()
    with open(sb, "w") as f:
        f.write(re.sub(r"^B4_GEN_CODE=\w+$", f"B4_GEN_CODE={code_sha256(GENERATION_CODE)}", text, flags=re.M))
    rp = os.path.join(code, "tools", "b5a_report.py")
    with open(rp) as f:
        text = f.read()
    with open(rp, "w") as f:
        f.write(text.replace('B4_GENERATION_CODE_SHA256 = "41b804c7b145a741298bfb5abb9a9ed5fa5477be3b5da69739dc05a0bbb286a7"',
                             f'B4_GENERATION_CODE_SHA256 = "{code_sha256(GENERATION_CODE)}"'))
    model = os.path.join(root, "models", "Qwen3.8-27B")
    os.makedirs(model)
    tree = []
    for i in range(32):
        data = f"fake model file {i}\n".encode()
        with open(os.path.join(model, f"f{i:02d}.txt"), "wb") as f:
            f.write(data)
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        tree.append({"type": "file", "oid": blob, "size": len(data), "path": f"f{i:02d}.txt"})
    with open(os.path.join(code, "data", "upstream", "qwen3.8-27b-tree-1d4bf0f.json"), "w") as f:
        json.dump(tree, f)
    bin_ = os.path.join(root, "bin")
    os.makedirs(bin_)
    _exe(os.path.join(bin_, "python-gpu"), PY_WRAPPER.format(python=sys.executable))
    _exe(os.path.join(bin_, "timeout"), TIMEOUT_STUB.format(python=sys.executable))
    _exe(os.path.join(bin_, "nvidia-smi"), NVSMI_STUB)
    return root, code


@unittest.skipUnless(shutil.which("bash"), "bash required")
class TestJobScriptDryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b4 = fake_b4(os.path.join(tmpdir(), "b4"))

    def job(self, code=None, root=None, **env):
        if code is None:
            root, code = deploy_copy()
        out = os.path.join(tmpdir(), "b5a-out")
        e = dict(os.environ, PATH=os.path.join(root, "bin") + os.pathsep + os.environ["PATH"],
                 ULTRON_CODE=code, B5A_PY=os.path.join(root, "bin", "python-gpu"), B5A_SPY=sys.executable,
                 B5A_SUITE=mini_suite(), B5A_B4=self.b4, B5A_OUT=out,
                 B5A_MODEL_CFG="configs/models/fake-oracle70.json",
                 ULTRON_MODEL_ROOT=os.path.join(root, "models"), CUDA_VISIBLE_DEVICES="dry-run",
                 SLURM_JOB_ID="dry")
        e.update(env)
        r = subprocess.run(["bash", os.path.join(code, "slurm", "b5a_gpu.sbatch")], env=e,
                           capture_output=True, text=True, timeout=600)
        return r, out

    def result(self, out):
        with open(os.path.join(out, "experiment-result.json")) as f:
            return json.load(f)

    def steps(self, out):
        with open(os.path.join(out, "steps.txt")) as f:
            return dict(line.split()[:2] for line in f if line.strip())

    def test_gate_pass_runs_bs8_repeats_and_every_analysis(self):
        r, out = self.job()
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
        res = self.result(out)
        self.assertEqual(res["production_batch_size"], 8)
        self.assertEqual(self.steps(out), {"verify": "0", "probe8": "0", "n8-a": "0", "n8-b": "0",
                                           "t-r": "0", "n1": "0"})
        for name in ("within", "cross-bs1", "cross-T", "bs1-vs-prod"):
            self.assertTrue(os.path.exists(os.path.join(out, f"repeat-{name}.json")), name)
        c = res["criteria"]
        self.assertEqual((c["C1_model_load"]["verdict"], c["C2_memory"]["verdict"],
                          c["C9_provenance"]["verdict"]), ("PASS", "PASS", "PASS"))
        # the fake backend records no token ids: exact repeats cannot be claimed, only text equality
        self.assertEqual(c["C3_repeat_within_job"]["verdict"], "INCONCLUSIVE")
        self.assertEqual(c["C4_repeat_cross_job_bs1"]["kind"], "budget")
        self.assertEqual(c["C5_repeat_cross_job_sampled"]["kind"], "same-config")
        self.assertEqual(c["C6_batch_size_consistency"]["kind"], "batch-size")
        plan = json.load(open(os.path.join(out, "experiment.json")))
        self.assertEqual(plan["code"]["commit"], "dryrun0000000000000000000000000000000000")

    def test_bs8_oom_falls_back_to_bs4(self):
        r, out = self.job(FAKE_PROBE_8="oom")
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        res = self.result(out)
        self.assertEqual(res["production_batch_size"], 4)
        self.assertIn("n4-a", self.steps(out))
        self.assertTrue(os.path.exists(os.path.join(out, "repeat-cross-bs4.json")))
        self.assertFalse(res["criteria"]["C2_memory"]["gates"]["bs8"]["pass"])
        self.assertEqual(res["criteria"]["C2_memory"]["verdict"], "PASS")     # passes at bs4

    def test_tight_memory_at_bs8_and_crashed_probe_at_bs4_mean_no_batched_runs(self):
        r, out = self.job(FAKE_PROBE_8="tight", FAKE_PROBE_4="crash")
        res = self.result(out)
        self.assertEqual(res["production_batch_size"], 0)
        st = self.steps(out)
        self.assertNotIn("n8-a", st)
        self.assertEqual((st["t-r"], st["n1"]), ("0", "0"))
        self.assertEqual(res["criteria"]["C2_memory"]["verdict"], "FAIL")
        self.assertEqual(res["criteria"]["C3_repeat_within_job"]["verdict"], "NOT_RUN")

    def test_crashed_probes_are_a_failed_memory_check_not_a_missing_one(self):
        r, out = self.job(FAKE_PROBE_8="crash", FAKE_PROBE_4="crash", B5A_SKIP="t-r n1")
        c2 = self.result(out)["criteria"]["C2_memory"]
        self.assertEqual(c2["verdict"], "FAIL")
        self.assertIn("rc=137", c2["gates"]["bs8"]["reasons"][0])

    def test_steps_that_cannot_fit_the_walltime_are_skipped_not_started(self):
        r, out = self.job(B5A_WALL_S="900", B5A_SKIP="n1")
        st = self.steps(out)
        self.assertEqual(st["verify"], "0")
        self.assertEqual(st["probe8"], "SKIPPED-walltime")      # 17 min > 900 s - 180 s reserve
        res = self.result(out)
        self.assertEqual(res["production_batch_size"], 0)
        self.assertEqual(res["criteria"]["C2_memory"]["verdict"], "NOT_RUN")   # skipped, not failed

    def test_refusals_before_any_gpu_work(self):
        root, code = deploy_copy()
        with open(os.path.join(code, "ultron_eval", "runner.py"), "a") as f:
            f.write("\n# drift\n")
        r, out = self.job(code=code, root=root)
        self.assertEqual(r.returncode, 2)
        self.assertIn("generation code", r.stdout)
        self.assertFalse(os.path.exists(out))
        root, code = deploy_copy()
        os.remove(os.path.join(code, "ultron_eval", "repeat.py"))
        r, _ = self.job(code=code, root=root)
        self.assertEqual(r.returncode, 2)
        self.assertIn("refusing", r.stdout)
        root, code = deploy_copy()
        r, out = self.job(code=code, root=root, B5A_OUT=self.b4)       # existing directory
        self.assertEqual(r.returncode, 2)
        self.assertIn("exists", r.stdout)


if __name__ == "__main__":
    unittest.main()
