"""EvalPlus v0.2.0 entry point for an already-approved isolated container."""

from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    if os.environ.get("QWEN_PILOT_SANDBOX") != "1":
        raise SystemExit("Use the approved isolated scoring runner")
    if version("evalplus") != "0.2.0":
        raise SystemExit("Expected EvalPlus 0.2.0")
    dataset = Path("/inputs/mbpp.jsonl")
    samples = Path("/inputs/samples.jsonl")
    rows = [json.loads(line) for line in samples.read_bytes().splitlines()]
    tests = [json.loads(line) for line in dataset.read_bytes().splitlines()]
    if not (len(rows) == len(tests) == len({r["task_id"] for r in rows}) == 20
            and {r["task_id"] for r in rows} == {r["task_id"] for r in tests}):
        raise SystemExit("Samples and benchmark must cover the same 20 unique IDs")
    work = Path("/work/samples.jsonl")
    with work.open("xb") as handle:
        with samples.open("rb") as source:
            shutil.copyfileobj(source, handle)
    os.environ["MBPP_OVERRIDE_PATH"] = str(dataset)
    from evalplus import evaluate

    cache = Path(evaluate.CACHE_DIR).resolve()
    if not cache.is_relative_to("/tmp"):
        raise SystemExit("Expected a fresh sandbox-local EvalPlus cache")
    cache.mkdir(parents=True, exist_ok=True)
    # Check the exact pilot coverage above instead of enforcing full-release
    # completeness. Deserialization, oracle generation and scoring are unchanged.
    evaluate.get_mbpp_plus = partial(evaluate.get_mbpp_plus, err_incomplete=False)
    sys.argv = [sys.argv[0], "--dataset", "mbpp", "--samples", str(work),
                "--parallel", "1", "--test-details", "--min-time-limit", "0.2",
                "--gt-time-limit-factor", "4.0"]
    evaluate.main()


if __name__ == "__main__":
    main()
