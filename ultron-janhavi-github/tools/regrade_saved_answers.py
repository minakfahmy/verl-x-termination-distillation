# Re-grade Mina's saved answers with the shared grader (first complete fenced block, 3 s, supplied tests)
import json, os, re, sys, random, subprocess, tempfile, resource
pkg = sys.argv[1]
def extract_first(text):
    b = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S); return b[0] if b else None
def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
def passes(ans, row):
    code = extract_first(ans) if ans else None
    if code is None: return False
    src = "\n".join(row["test_imports"]) + "\n" + code + "\n\n" + "\n".join(row["tests"]) + "\n"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "prog.py"); open(p, "w").write(src)
        try: return subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, timeout=3,
                                   preexec_fn=limits, env={}).returncode == 0
        except subprocess.TimeoutExpired: return False
def grade(path, key):
    out = {}
    for line in open(path):
        r = json.loads(line); a = r[key]; ok = passes(a["answer"], r); nat = bool(a["natural"])
        out[r["task_id"]] = {"U": float(nat and ok), "F": float(ok), "premature": float(nat and not ok), "closed": float(nat)}
    return out
arms = {"T0": grade(f"{pkg}/results/s_evaluation.jsonl", "original"),
        "T0_check": grade(f"{pkg}/results/d1_evaluation_complete.jsonl", "original"),
        "S": grade(f"{pkg}/results/s_evaluation.jsonl", "trained"),
        "D1": grade(f"{pkg}/results/d1_evaluation_complete.jsonl", "trained")}
for a, g in arms.items():
    t = {k: int(sum(v[k] for v in g.values())) for k in ("closed", "U", "F", "premature")}
    print(f"{a:8s} n={len(g)} closed={t['closed']} U={t['U']} F={t['F']} gap={t['F']-t['U']} premature={t['premature']}")
def boot(a, b, n=10000, seed=0):
    ids = sorted(set(a) & set(b)); d = [b[i] - a[i] for i in ids]; rng = random.Random(seed)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), m[int(.025 * n)], m[int(.975 * n) - 1]
for x, y in [("T0", "S"), ("T0", "D1"), ("S", "D1")]:
    for k in ("U", "F", "gap", "premature", "closed"):
        f = (lambda g: {i: v["F"] - v["U"] for i, v in g.items()}) if k == "gap" else (lambda g, k=k: {i: v[k] for i, v in g.items()})
        e, lo, hi = boot(f(arms[x]), f(arms[y]))
        print(f"{y:>2} - {x:<2} {k:<10} {e:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  {'real difference' if lo > 0 or hi < 0 else 'could be luck'}")
