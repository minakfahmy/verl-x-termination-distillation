#!/usr/bin/env python3
"""Build teacher-qualification token sequences from OUR OWN source code (no evaluation or benchmark data).

Each sequence = chat-formatted user turn ("Read the following code ...") + the assistant generation prompt +
"<think>\\n" + code text, truncated to an exact target length. score_from = the first token after the prompt, so
every scored position is code read inside a think block (p(</think>) at line ends is then meaningful).

    kd_make_seqs.py --tokenizer DIR --src DIR --lengths 512,2048,8192,12288 --per-length 2 --out seqs.jsonl
    kd_make_seqs.py --tokenizer DIR --src DIR --counts 12288:4,8192:2,4096:2 --id-prefix v2 \
        --exclude OLD.jsonl [--exclude ...] --out seqs.jsonl      (J-T1 v2: fresh sequences only)
    kd_make_seqs.py ... --src DIR --glob 'test_kd_*.py' ...    (only matching files; the row records source_glob)

--exclude: no scored span may share a --fresh-window-token window with the scored span of any row of an earlier
sequence file, or with another row of this build (repeated boilerplate in the corpus would otherwise recur). Rows are still taken in corpus order; a candidate that shares one is skipped (the next n tokens are
tried) and counted, and the corpus is never wrapped around.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def corpus(src: Path, glob: str = "*.py") -> str:
    parts = []
    for p in sorted(src.rglob(glob)):
        if "__pycache__" in p.parts:
            continue
        parts.append(f"# file: {p.relative_to(src)}\n{p.read_text(errors='replace')}\n")
    if not parts:
        raise SystemExit(f"no .py files under {src}")
    return "".join(parts)


def fixed_prompt(tok) -> list:
    """The exact token prefix of every qualification sequence (checked token-for-token by kd_teacher own_code_only)."""
    prompt = tok.apply_chat_template([{"role": "user", "content": "Read the following code and explain what it does."}],
                                     tokenize=True, add_generation_prompt=True)
    if hasattr(prompt, "input_ids"):
        prompt = prompt["input_ids"]
    think = tok.encode("<think>\n", add_special_tokens=False)
    if list(prompt[-len(think):]) != think:
        prompt = list(prompt) + think
    return list(prompt)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--glob", default="*.py", help="file pattern under --src (J-T1 v3: test_kd_*.py under tests)")
    ap.add_argument("--lengths", default="512,2048,8192,12288")
    ap.add_argument("--per-length", type=int, default=2)
    ap.add_argument("--counts", help="L:n,... sequences per length, in this order (overrides --lengths/--per-length)")
    ap.add_argument("--id-prefix", default="qual")
    ap.add_argument("--exclude", action="append", default=[], help="an earlier sequence file (repeatable)")
    ap.add_argument("--fresh-window", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    prompt = fixed_prompt(tok)
    body = tok.encode(corpus(Path(a.src), a.glob), add_special_tokens=False)
    plan = ([(int(L), int(c)) for L, c in (x.split(":") for x in a.counts.split(","))] if a.counts
            else [(int(L), a.per_length) for L in a.lengths.split(",")])
    used = old_windows(a.exclude, a.fresh_window)
    rows, off, skipped = [], 0, 0
    for L, count in plan:
        n = L - len(prompt)
        for j in range(count):
            if n > len(body):
                raise SystemExit(f"corpus has {len(body)} tokens, need {n}")
            while True:
                if off + n > len(body):
                    if used is not None:
                        raise SystemExit("corpus exhausted before enough fresh sequences were found")
                    off = 0
                if used is None or not shares_window(body[off:off + n], used, a.fresh_window):
                    break
                off += n
                skipped += 1
            ids = list(prompt) + body[off:off + n]
            if used is not None:      # rows of this build must not share a window with each other either
                used.update(tuple(ids[len(prompt) + i:len(prompt) + i + a.fresh_window])
                            for i in range(n - a.fresh_window + 1))
            off += n
            row = {"id": f"{a.id_prefix}-{L}-{j}", "ids": ids, "score_from": len(prompt), "source": f"own-code:{a.src}",
                   "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
            if a.glob != "*.py":
                row["source_glob"] = a.glob
            rows.append(row)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} sequences, prompt {len(prompt)} tokens, corpus {len(body)} tokens, "
          f"{skipped} candidate(s) skipped as not fresh -> {a.out}")


def old_windows(paths, w: int):
    """Every w-token window of the scored spans in earlier sequence files (None = no freshness check)."""
    if not paths:
        return None
    out = set()
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                span = r["ids"][int(r["score_from"]):]
                out.update(tuple(span[i:i + w]) for i in range(len(span) - w + 1))
    return out


def shares_window(span, used: set, w: int) -> bool:
    return any(tuple(span[i:i + w]) in used for i in range(len(span) - w + 1))


if __name__ == "__main__":
    main()
