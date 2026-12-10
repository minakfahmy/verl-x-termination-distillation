"""Phase 5.7: D2 (termination-aware arm) is WITHHELD from real runs.

J-T1 v3 qualifies average KD fidelity for the S and D1 arms only. D2 also uses teacher p(</think>) rankings, which need
their own signed release rule (backlog B-10, docs/kd_phase5_7_20261031/distill/A4_DECISION_DOCUMENT.md). Until that
rule is signed and a gate checks its release report, every real entry point that could build or train D2 refuses
(independent review R3 findings F9 and F10; independent review R3 item 2 of its release-rule section). Synthetic / mock runs are unaffected.

Phase 5.8: the B-10 v2 rule (docs/kd_phase5_8_20261031/A4_RELEASE_RULE_V2_PROPOSED.md, verlx_harness/kd/a4release.py)
adds a separate signed VALIDATION mode (kd_pilot.py probe-gen --a4-validation) that collects the release-test probes
only; it refuses while a4release.SIGNED_RULE_DOC_SHA256 is None and never builds or trains D2. Nothing in that mode
reads or changes D2_WITHHELD: production D2 stays withheld here until a RELEASE report and its binding gate exist.
"""
D2_WITHHELD = True
MESSAGE = "real D2 is WITHHELD until a signed D2 release rule (B-10) and its gate exist"


def refuse_real_d2(where: str) -> None:
    if D2_WITHHELD:
        raise SystemExit(f"refusing ({where}): {MESSAGE}")
