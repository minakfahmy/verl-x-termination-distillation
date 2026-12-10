#!/usr/bin/env python3
"""Rollouts -> verified closure pool, for the S / D1 / D2 study (report section 4, steps 1-2).

    kd_pool.py prompts --problems PUBLIC.jsonl --template TEMPLATE.txt --out prompts.jsonl
        training problems (public statement fields only) -> the prompts file tools/sdgen_bench.py --mode e2e reads
    kd_pool.py answers --gen generations-r1.jsonl --out answers.jsonl
        sdgen rows -> grading inputs for tools/kd_grade.py (one answer per rollout: natural or forced)
    kd_pool.py build --gen generations-r1.jsonl --verdicts verdicts.jsonl --prompts prompts.jsonl
                     --ultron-core DIR --model-config JSON --gen-config JSON --out pool.jsonl
        graded rollouts -> pool rows (pipeline.example_from_sdgen). Prompt token ids come from the generation row
        (meta.prompt_token_ids, written by sdgen_bench); for older rows they are re-rendered with ULTRON-Core's own
        ChatFormatter (--ultron-core ...). Every row's prompt length must equal its n_prompt_tokens, and the prompt
        text hash must match, so a formatting drift can never enter the pool silently.

PUBLIC.jsonl rows: {"problem_id", "statement", "starter_code"?, "split": "train", "source_id"}. Hidden tests are
never read here; the template may use {statement} and {starter_code}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

FORBIDDEN_FIELDS = ("tests", "hidden_tests", "private_test_cases", "solutions", "reference_solution")


def rj(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def wj(p, rows):
    Path(p).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def frozen_cue(repo=REPO) -> str:
    """The cue the frozen C4096 runner forced: FROZEN_CONFIG_C4096.json policy.cue (Phase 5.4: the top-level key this
    tool used to read does not exist, so kd_pool build failed on the first real rollouts, grade job <job-id>)."""
    return json.loads((Path(repo) / "p3conf" / "FROZEN_CONFIG_C4096.json").read_text())["policy"]["cue"]


def make_prompts(problems, template: str) -> list:
    out = []
    for p in problems:
        bad = [f for f in FORBIDDEN_FIELDS if f in p]
        if bad:
            raise SystemExit(f"{p['problem_id']}: public problem file carries hidden fields {bad}; refusing")
        if p.get("split") != "train":
            raise SystemExit(f"{p['problem_id']}: not a training-split problem")
        prompt = template.format(statement=p["statement"], starter_code=p.get("starter_code", ""))
        out.append({"item_id": p["problem_id"], "area": "coding", "prompt": prompt, "prompt_sha256": sha(prompt),
                    "item_digest": sha(json.dumps(p, sort_keys=True)), "source_id": p.get("source_id")})
    return out


def rollout_id(row) -> str:
    return f"{row['item_id']}#r{row['repeat']}s{row['meta']['seed']}"


def make_answers(gen_rows) -> list:
    return [{"problem_id": r["item_id"], "candidate_id": rollout_id(r), "text": r["text"],
             "kind": "natural" if r["meta"]["sdgen"]["closed_naturally"] else "forced"} for r in gen_rows
            if r.get("error") is None]


def build_pool(gen_rows, verdicts, prompts, format_ids, *, close_id, cue_ids, closure_ids, end_ids,
               budget_closure="plain", sandbox_record_sha=None, tests_sha=None, decode=None, stop_ids=None) -> tuple:
    """Graded rollouts -> verified pool. Every verdict is fully bound (review f0dc1188 R3): problem, answer hash of the
    graded text, tests digest (equal to the approved per-problem digest when tests_sha is given), sandbox record
    (equal to sandbox_record_sha when given); no duplicate rollout ids; and, with a tokenizer, the graded answer text
    must be the verbatim decoding of the output ids that will train. stop_ids: every id that ends a turn (the frozen
    stop tokens <|im_end|> and <|endoftext|>); the generators strip whichever one ended the row from its text, so the
    decoding check strips it too (default: end_ids)."""
    from verlx_harness.kd import pipeline as P, termination as TM
    from verlx_harness.kd.sandbox import sha256_text
    by_prompt = {p["item_id"]: p for p in prompts}
    if len(by_prompt) != len(prompts):
        raise SystemExit("duplicate prompt ids")
    v = {}
    for x in verdicts:
        cid = x["candidate_id"]
        missing = [k for k in ("problem_id", "answer_sha256", "tests_sha256", "sandbox_record_sha256", "passed") if k not in x]
        if missing:
            raise SystemExit(f"{cid}: verdict lacks {missing}")
        if cid in v:
            raise SystemExit(f"duplicate verdict {cid}")
        if x.get("verdict") == "blocked_isolation":
            raise SystemExit(f"{cid}: not graded (sandbox not qualified)")
        if sandbox_record_sha is not None and x["sandbox_record_sha256"] != sandbox_record_sha:
            raise SystemExit(f"{cid}: graded under another sandbox record")
        if tests_sha is not None and x["tests_sha256"] != tests_sha.get(x["problem_id"]):
            raise SystemExit(f"{cid}: graded against an unapproved hidden-test set")
        v[cid] = x
    seen, pool = set(), []
    stats = {"rollouts": 0, "natural": 0, "forced": 0, "verified": 0, "ungraded": 0}
    for r in gen_rows:
        if r.get("error") is not None:
            continue
        cid = rollout_id(r)
        if cid in seen:
            raise SystemExit(f"duplicate rollout id {cid}")
        seen.add(cid)
        stats["rollouts"] += 1
        p = by_prompt[r["item_id"]]
        if sha(p["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"{r['item_id']}: generation was made from a different prompt")
        if cid not in v:
            stats["ungraded"] += 1
            continue
        x = v[cid]
        if x["problem_id"] != r["item_id"]:
            raise SystemExit(f"{cid}: verdict problem does not match the rollout")
        if x["answer_sha256"] != sha256_text(r["text"]):
            raise SystemExit(f"{cid}: verdict was produced for a different answer text")
        if decode is not None:
            body = list(r["meta"]["output_token_ids"])
            if body and body[-1] in (end_ids if stop_ids is None else stop_ids):
                body = body[:-1]
            pre = r["meta"].get("assistant_prefix", "")
            if pre + decode(body) != r["text"]:
                raise SystemExit(f"{cid}: graded text is not the decoding of the output ids that would train")
        prompt_ids = r["meta"].get("prompt_token_ids")          # exact ids sdgen generated from (preferred)
        if prompt_ids is None:
            if format_ids is None:
                raise SystemExit(f"{r['item_id']}: row has no prompt_token_ids and no formatter was given")
            prompt_ids = format_ids(p["prompt"])
        nat = r["meta"]["sdgen"]["closed_naturally"]
        stats["natural" if nat else "forced"] += 1
        ex = P.example_from_sdgen(r, list(prompt_ids), close_id=close_id, cue_ids=cue_ids,
                                  closure_ids=closure_ids, end_ids=end_ids,
                                  verdict_natural=nat and x["passed"],
                                  verdict_budget=(not nat) and x["passed"], budget_closure=budget_closure)
        if ex is not None:
            ex.update(split="train", seq_ids_sha256=TM.ids_sha(ex["ids"]), source_id=p.get("source_id"),
                      verdict_evidence_sha256=x.get("evidence_sha256"), sandbox_record_sha256=x["sandbox_record_sha256"],
                      tests_sha256=x["tests_sha256"])
            pool.append(ex)
            stats["verified"] += 1
    stats["yield"] = stats["verified"] / stats["rollouts"] if stats["rollouts"] else 0.0
    return pool, stats


def ultron_formatter(core, model_cfg, gen_cfg, tokenizer_dir):
    sys.path.insert(0, str(core))
    from transformers import AutoTokenizer
    from ultron_eval.backends.hf import ChatFormatter
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    fmt = ChatFormatter(tok, json.loads(Path(model_cfg).read_text()), json.loads(Path(gen_cfg).read_text()))
    return lambda prompt: fmt.format(prompt).ids, tok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prompts")
    s.add_argument("--problems", required=True)
    s.add_argument("--template", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--isolation", help="held-out isolation attestation (verlx_harness.kd.isolation attest)")
    s.add_argument("--heldout-sha256", help="the PUBLISHED sealed held-out manifest digest")
    s = sub.add_parser("answers")
    s.add_argument("--gen", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("build")
    for f in ("--gen", "--verdicts", "--prompts", "--tokenizer", "--out"):
        s.add_argument(f, required=True)
    for f in ("--ultron-core", "--model-config", "--gen-config", "--cue"):      # only for rows without prompt ids
        s.add_argument(f)
    s.add_argument("--budget-closure", choices=("plain", "cue"), default="plain")
    s.add_argument("--sandbox-record-sha", required=True, help="sha256 of the qualified sandbox record")
    s.add_argument("--isolation", help="held-out isolation attestation (verlx_harness.kd.isolation attest)")
    s.add_argument("--heldout-sha256", help="the PUBLISHED sealed held-out manifest digest")
    a = ap.parse_args(argv)
    if a.cmd == "prompts":
        from verlx_harness.kd import isolation as ISO
        probs = rj(a.problems)
        try:                               # review e146fad2 H2: no problem reaches a rollout unless cleared
            ISO.require(a.isolation, a.heldout_sha256, [p["problem_id"] for p in probs], "kd_pool prompts")
        except ISO.IsolationError as e:
            raise SystemExit(f"refusing: {e}") from None
        rows = make_prompts(probs, Path(a.template).read_text())
        wj(a.out, rows)
        print(f"{len(rows)} prompts")
    elif a.cmd == "answers":
        rows = make_answers(rj(a.gen))
        wj(a.out, rows)
        print(f"{len(rows)} answers")
    else:
        from verlx_harness.kd import isolation as ISO
        gen, prompts_in = rj(a.gen), rj(a.prompts)
        # review 464794f3 (H2): the pool boundary itself is gated, before any tokenizer or model is loaded
        if any(((r.get("meta") or {}).get("kd") or {}).get("kind") == "eval" for r in gen):
            raise SystemExit("refusing: evaluation generations can never enter the training pool")
        try:
            ISO.require(a.isolation, a.heldout_sha256, sorted({r["item_id"] for r in gen} |
                                                              {p["item_id"] for p in prompts_in}), "kd_pool build")
        except ISO.IsolationError as e:
            raise SystemExit(f"refusing: {e}") from None
        from verlx_harness.kd.termination import QWEN38_IDS as Q
        if a.ultron_core:
            fmt, tok = ultron_formatter(a.ultron_core, a.model_config, a.gen_config, a.tokenizer)
        else:
            from transformers import AutoTokenizer
            fmt, tok = None, AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
        cue_ids = tok.encode(frozen_cue() if a.cue is None else a.cue, add_special_tokens=False)
        verbatim = lambda ids: tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)  # noqa: E731
        pool, stats = build_pool(gen, rj(a.verdicts), prompts_in, fmt, close_id=Q["think_close"],
                                 cue_ids=cue_ids, closure_ids=[Q["think_close"], Q["double_newline"]],
                                 end_ids=[Q["im_end"]], stop_ids=[Q["im_end"], Q["endoftext"]],
                                 budget_closure=a.budget_closure,
                                 sandbox_record_sha=a.sandbox_record_sha, decode=verbatim)
        wj(a.out, pool)
        Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
        print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
