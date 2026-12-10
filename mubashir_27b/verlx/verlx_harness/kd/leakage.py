"""Public statement examples vs genuine leakage: the hidden-material pre-filter of docs/KD_H4_PLAN.md section 9.

STATUS (Phase 5.1): wired into tools/kd_pilot.py leakcheck and screen-pool through verlx_harness/kd/screening.py
as the opt-in public-example policy "strip" (default "keep" = strict); the clearance records the policy (schema 2,
clearance.py). tools/kd_h4.py is unchanged (H4 stays strict). Nothing in this module reads files, decodes tokens or
executes anything: it is a pure function over strings.

Why: CodeContests private (and generated) tests often repeat the public examples printed in the statement, so the
very strings the model must see in the prompt also sit in the hidden set, and the 13-gram / verbatim screen
(termination.LeakageGuard) rejects the problem although nothing hidden leaked (12 of 12 H4 pre-screen rejections
were of this kind, all inside the prompt). Owner decision 2026-10-28: public statement examples are a separate
category from genuine leakage. Section 9 asks to (1) remove from each problem's hidden set every string that occurs
verbatim among that problem's public examples, (2) record the number removed per problem in the clearance, (3)
screen the whole sequence against the REMAINING hidden material with zero tolerance, (4) report public-example-only
exclusions separately.

Semantics of strip_public_examples (deliberately narrow, so it can never admit private-test or reference-program
text):
  * a hidden string is dropped only if, after `normalise`, it is EQUAL to a normalised public example of the SAME
    problem id; never by substring in either direction, never across problems;
  * `normalise` right-strips every line and right-strips the whole string (trailing spaces, trailing newlines,
    trailing blank lines). Nothing else: no left-stripping, no case folding, no inner-whitespace collapsing, so
    "1  2" and "1 2" stay different and " 1 2" and "1 2" stay different;
  * surviving strings keep their order; duplicates of a public example are each dropped and each counted;
  * every problem of `hidden` keeps its key in the result, with an EMPTY list when all its strings were public
    examples. An empty list is what kd_pilot.screen reports in its "problems without hidden material" list
    (uncovered), and a clearance with uncovered problems clears nothing (clearance.Clearance.ok), so an emptied
    problem is reported, not silently cleared. `emptied_problems` lists them explicitly for the clearance record.

Serialisation caveat for the future wiring: kd_pilot.hidden_material stores each test twice, as
json.dumps(test, sort_keys=True) and as the raw field values (input, output). The caller must build the public
example strings with the SAME serialisations (both forms), or the JSON form of a public example survives the strip.
"""
from __future__ import annotations


def normalise(s: str) -> str:
    """Right-strip every line, then right-strip the whole string. The only normalisation applied."""
    if not isinstance(s, str):
        raise TypeError(f"hidden / public strings must be str, got {type(s).__name__}")
    return "\n".join(line.rstrip() for line in s.split("\n")).rstrip()


def _check(name: str, d: dict) -> None:
    if not isinstance(d, dict):
        raise TypeError(f"{name} must be a dict problem_id -> list of str")
    for pid, strings in d.items():
        if not isinstance(pid, str):
            raise TypeError(f"{name}: problem id {pid!r} is not a str")
        if isinstance(strings, (str, bytes)) or not isinstance(strings, (list, tuple)):
            raise TypeError(f"{name}[{pid!r}] must be a list of str, got {type(strings).__name__}")
        for s in strings:
            if not isinstance(s, str):
                raise TypeError(f"{name}[{pid!r}] contains a non-str entry ({type(s).__name__})")


def strip_public_examples(hidden: dict, public: dict) -> tuple:
    """(filtered hidden, removed counts). hidden / public: problem_id -> list of str.

    filtered: a NEW dict with exactly the keys of `hidden`, each value a new list holding, in the original order,
    every hidden string whose normalised form is not equal to the normalised form of some public example of the
    same problem id. removed: problem_id -> number of hidden strings dropped, with an entry (possibly 0) for every
    problem of `hidden`. Inputs are not mutated. Public examples of a problem absent from `hidden` are ignored.
    """
    _check("hidden", hidden)
    _check("public", public)
    pub_norm = {pid: {normalise(s) for s in strings} for pid, strings in public.items()}
    filtered, removed = {}, {}
    for pid, strings in hidden.items():
        keep, n_removed = [], 0
        pn = pub_norm.get(pid, set())
        for s in strings:
            if pn and normalise(s) in pn:
                n_removed += 1
            else:
                keep.append(s)
        filtered[pid] = keep
        removed[pid] = n_removed
    return filtered, removed


def emptied_problems(hidden: dict, filtered: dict) -> list:
    """Problem ids that had hidden material before the strip and none after it (sorted). These must be reported
    in the clearance as uncovered / public-example-only; they are never treated as cleared."""
    return sorted(pid for pid, strings in hidden.items() if strings and not filtered.get(pid))


def strip_report(hidden: dict, filtered: dict, removed: dict) -> dict:
    """The record section 9 asks for in the clearance: per-problem removed counts and the emptied problems."""
    return {"public_examples_removed": {pid: int(n) for pid, n in sorted(removed.items())},
            "emptied_by_public_examples": emptied_problems(hidden, filtered),
            "n_problems": len(hidden), "n_strings_before": sum(len(v) for v in hidden.values()),
            "n_strings_after": sum(len(v) for v in filtered.values())}
