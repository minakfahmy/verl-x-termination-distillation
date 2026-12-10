"""Phase 5.4 (O-15 Option B): student-trace ledger, stop-label sources, trace inputs and the synthetic chain.
CPU only; nothing is executed (the synthetic verifier compares strings)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from verlx_harness.kd import student_traces as ST, termination as TM  # noqa: E402

NL = 6


CUE = [11, 12]


def gen_row(pid, rep, *, nat=True, forced=False, think=12, error=None):
    out = [7, NL] * (think // 2) + ([5] if nat else CUE if forced else []) + [8, 9, 3]
    return {"item_id": pid, "repeat": rep, "n_prompt_tokens": 4, "prompt_sha256": "p" + pid, "error": error,
            "meta": {"seed": 100 + rep, "output_token_ids": out,
                     "sdgen": {"closed_naturally": nat, "forced": forced, "think_tokens": think, "answer_tokens": 3,
                               "finish": "stop"}}}


def pool_row(r, kind="natural"):
    """As pipeline.example_from_sdgen builds it from the rollout (natural: prompt + output; budget: the cue is
    replaced by the plain closure)."""
    out, t = r["meta"]["output_token_ids"], r["meta"]["sdgen"]["think_tokens"]
    ids = [1, 2, 3, 4] + (list(out) if kind == "natural" else out[:t] + [5, NL] + out[t + len(CUE):])
    return {"example_id": ST.rollout_id(r), "problem_id": r["item_id"], "ids": ids, "prompt_len": 4, "think_start": 4,
            "score_from": 4, "verified_stop": 4 + t, "close_pos": 4 + t, "stop_kind": kind, "answer_ids": [8, 9, 3],
            **({"budget_closure": "plain"} if kind == "budget" else {})}


def verdict(r, passed=True, v="success"):
    return {"candidate_id": ST.rollout_id(r), "problem_id": r["item_id"], "passed": passed,
            "verdict": v if passed else "failure", "tests_sha256": "t", "sandbox_record_sha256": "rec",
            "answer_sha256": "a", "evidence_sha256": "e"}


PROV = {"code_commit": "abc", "student": "s", "policy_sha256": "p", "prompts_sha256": "q", "problems_sha256": "r",
        "sandbox_record_sha256": "rec", "isolation_sha256": "i", "job_ids": [1]}
FROZEN = {"policy": {"frozen": True}, "synthetic": False}


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.nat = gen_row("p1", 1)
        self.forced = gen_row("p2", 1, nat=False, forced=True)
        self.fail = gen_row("p3", 1)
        self.err = gen_row("p4", 1, error="oom")
        self.noclose = gen_row("p5", 1, nat=False, forced=False)
        self.rows = [self.nat, self.forced, self.fail, self.err, self.noclose]
        self.ver = [verdict(self.nat), verdict(self.forced), verdict(self.fail, passed=False)]
        self.pool = [pool_row(self.nat), pool_row(self.forced, "budget")]

    def build(self, **kw):
        return ST.build_ledger(self.rows, self.ver, self.pool, FROZEN, PROV, newline_ids=[NL], min_gap=2, **kw)

    def test_every_rollout_is_ledgered_and_observed_stops_are_kept_apart(self):
        led, s = self.build()
        self.assertEqual(s["rollouts"], 5)
        self.assertEqual(s["termination"], {"budget_forced": 1, "error": 1, "natural_close": 2, "no_close": 1})
        by = {r["trace_id"]: r for r in led}
        nat = by[ST.rollout_id(self.nat)]
        self.assertEqual(nat["observed_termination"], "natural_close")
        obs = [l for l in nat["labels"] if l["source"] == "observed"]
        heur = [l for l in nat["labels"] if l["source"] == "heuristic"]
        self.assertEqual(obs, [{"source": "observed", "kind": "natural_close", "position": 16, "think_start": 4}])
        self.assertFalse(heur[0]["used_as_label"])
        self.assertTrue(heur[0]["positions"])
        self.assertEqual(by[ST.rollout_id(self.forced)]["labels"][0]["kind"], "budget_forced")
        self.assertEqual(s["eligible"], 2)
        self.assertEqual(s["by_termination"]["natural_close"], {"graded": 2, "passed": 1})

    def test_ineligibility_reasons(self):
        led, s = self.build()
        by = {r["problem_id"]: r for r in led}
        self.assertEqual(by["p3"]["reasons"], ["failed_verification"])
        self.assertEqual(by["p4"]["reasons"], ["generation_error"])
        self.assertEqual(by["p5"]["reasons"], ["no_closure"])
        led2, _ = ST.build_ledger(self.rows, self.ver, self.pool, FROZEN, PROV, max_tokens=10)
        self.assertIn("too_long", {r["problem_id"]: r for r in led2}["p1"]["reasons"])

    def test_answer_cap_truncation_is_never_eligible(self):
        """Defect S4: a PASSING rollout whose answer phase ended on the token cap is excluded (natural and forced),
        a failing capped one keeps both reasons, and an uncapped row is unaffected."""
        def capped(r):
            return dict(r, meta=dict(r["meta"], sdgen=dict(r["meta"]["sdgen"], finish=ST.ANSWER_CAP)))
        nat, forced, fail = capped(self.nat), capped(self.forced), capped(self.fail)
        rows = [nat, forced, fail, self.err, self.noclose]
        led, s = ST.build_ledger(rows, self.ver, self.pool, FROZEN, PROV, newline_ids=[NL], min_gap=2)
        by = {r["problem_id"]: r for r in led}
        self.assertEqual(by["p1"]["reasons"], ["answer_truncated"])
        self.assertEqual(by["p2"]["reasons"], ["answer_truncated"])
        self.assertEqual(by["p3"]["reasons"], ["failed_verification", "answer_truncated"])
        self.assertFalse(by["p1"]["eligible"] or by["p2"]["eligible"])
        self.assertTrue(by["p1"]["passed"])
        self.assertEqual(s["eligible"], 0)
        self.assertEqual(s["reasons"]["answer_truncated"], 3)
        self.assertEqual(ST.candidate_rows(self.pool, led), [])
        # error / no-close rows are not observed stops: their finish never adds the reason
        self.assertEqual(by["p4"]["reasons"], ["generation_error"])
        led2, s2 = self.build()
        self.assertEqual(s2["eligible"], 2)
        self.assertNotIn("answer_truncated", s2["reasons"])

    def test_passing_tests_never_validate_the_reasoning(self):
        led, s = self.build()
        self.assertFalse(s["reasoning_validated"])
        for r in led:
            if r["verification"]:
                self.assertEqual(r["verification"]["scope"], ST.VERIFICATION_SCOPE)
                self.assertFalse(r["verification"]["reasoning_validated"])

    def test_inconsistent_inputs_are_refused(self):
        with self.assertRaisesRegex(ST.TraceError, "did not pass"):
            ST.build_ledger(self.rows, self.ver, self.pool + [pool_row(self.fail)], FROZEN, PROV)
        with self.assertRaisesRegex(ST.TraceError, "disagrees"):
            ST.build_ledger(self.rows, self.ver, [dict(pool_row(self.nat), stop_kind="budget")], FROZEN, PROV)
        with self.assertRaisesRegex(ST.TraceError, "frozen"):
            ST.build_ledger(self.rows, self.ver, self.pool, {"policy": {"frozen": False}}, PROV)
        with self.assertRaisesRegex(ST.TraceError, "provenance"):
            ST.build_ledger(self.rows, self.ver, self.pool, FROZEN, dict(PROV, isolation_sha256=None))
        with self.assertRaisesRegex(ST.TraceError, "duplicate verdict"):
            ST.build_ledger(self.rows, self.ver + self.ver[:1], self.pool, FROZEN, PROV)
        with self.assertRaisesRegex(ST.TraceError, "not graded"):
            ST.build_ledger(self.rows, [dict(self.ver[0], verdict="blocked_isolation")], [], FROZEN, PROV)
        with self.assertRaisesRegex(ST.TraceError, "synthetic"):
            ST.build_ledger(self.rows, self.ver, self.pool, dict(FROZEN, synthetic=True), PROV)

    def test_summary_and_ledger_are_sealed(self):
        led, s = self.build()
        ST.verify_summary(s, led)
        with self.assertRaisesRegex(ST.TraceError, "self_digest"):
            ST.verify_summary(dict(s, eligible=99), led)
        led[0]["passed"] = not led[0]["passed"]
        with self.assertRaisesRegex(ST.TraceError, "another ledger"):
            ST.verify_summary(s, led)

    # test_candidate_rows_carry_stop_metadata_and_refuse_supplied_rows: removed in the portfolio export (needs material not exported; see PROVENANCE.md)

    def test_error_row_real_shape_is_ledgered(self):
        err = {"item_id": "p6", "repeat": 1, "n_prompt_tokens": 4, "prompt_sha256": "x", "error": "oom",
               "finish_reason": "error", "meta": {"continuation": {}, "seed": 7}}
        led, s = ST.build_ledger(self.rows + [err], self.ver, self.pool, FROZEN, PROV)
        self.assertEqual({r["problem_id"]: r for r in led}["p6"]["reasons"], ["generation_error"])
        with self.assertRaisesRegex(ST.TraceError, "no seed"):
            ST.build_ledger([dict(err, meta={"continuation": {}})], [], [], FROZEN, PROV)

    def test_foreign_pool_ids_are_refused(self):
        foreign = dict(self.pool[0], ids=self.pool[0]["ids"][:-1] + [42])
        with self.assertRaisesRegex(ST.TraceError, "own output tokens"):
            ST.build_ledger(self.rows, self.ver, [foreign, self.pool[1]], FROZEN, PROV)
        moved = dict(self.pool[1], verified_stop=self.pool[1]["verified_stop"] + 1)
        with self.assertRaisesRegex(ST.TraceError, "thinking tokens"):
            ST.build_ledger(self.rows, self.ver, [self.pool[0], moved], FROZEN, PROV)
        with self.assertRaisesRegex(ST.TraceError, "problem or prompt length"):
            ST.build_ledger(self.rows, self.ver, [dict(self.pool[0], prompt_len=3), self.pool[1]], FROZEN, PROV)

    def test_wrong_record_and_wrong_answer_are_refused(self):
        with self.assertRaisesRegex(ST.TraceError, "sandbox record"):
            ST.build_ledger(self.rows, self.ver, self.pool, FROZEN, dict(PROV, sandbox_record_sha256="other"))
        rows = [dict(r, text="answer") for r in self.rows]
        with self.assertRaisesRegex(ST.TraceError, "another answer text"):
            ST.build_ledger(rows, self.ver, self.pool, FROZEN, PROV)

    def test_wrong_stop_fields_are_refused_at_export(self):
        led, _ = self.build()
        rows = ST.candidate_rows(self.pool, led)
        moved = dict(rows[0], verified_stop=rows[0]["verified_stop"] - 2)
        other = dict(rows[0], problem_id="p9")
        relabelled = dict(rows[0], observed_termination="budget_forced")
        self.assertEqual(len(ST.check_student_rows([moved, other, relabelled], led)), 3)

    def test_budget_forced_label_records_the_closure_transformation(self):
        led, _ = self.build()
        lab = {r["problem_id"]: r for r in led}["p2"]["labels"][0]
        self.assertEqual((lab["kind"], lab["budget_closure"], lab["answer_regenerated"]), ("budget_forced", "plain", False))

    def test_censored_attempts_are_reported_not_dropped(self):
        _, s = self.build(planned=["p1", "p2", "p3", "p4", "p5", "p6", "p7"])
        self.assertEqual((s["planned_problems"], s["unstarted_or_censored"]), (7, ["p6", "p7"]))
        with self.assertRaisesRegex(ST.TraceError, "unplanned"):
            self.build(planned=["p1"])
        self.assertEqual(s["verdicts"], {"failure": 1, "success": 2})


class StopLabelSourceTests(unittest.TestCase):
    def _resolve(self, teacher):
        e = pool_row(gen_row("p1", 1))
        e["example_id"] = "x"
        cands = TM.candidate_stops(e["ids"], 4, 16, [NL], 2)
        q = {str(t): (0.5 if teacher else None) for t in cands}
        rec = TM.StopRecord("x", "p1", TM.ids_sha(e["ids"]), "s", 16, "natural", cands, q, list(cands))
        from verlx_harness.kd.sandbox import VerifyResult
        ans = {t: [8, 3] for t in cands}
        ver = {t: VerifyResult("p1", True, "success", "a", "t", "r", "e") for t in cands}
        d2, rec = TM.resolve_stop(e, rec, ans, ver, TM.LeakageGuard({}), lambda ids: "", close_ids=[5],
                                  end_ids=[3], sequential=False)
        return d2

    def test_teacher_free_stops_are_never_labelled_teacher_selected(self):
        self.assertEqual(self._resolve(False)["stop_label_source"], "verification_only_earliest")
        self.assertEqual(self._resolve(True)["stop_label_source"], "teacher_selected_verified")
        self.assertEqual(self._resolve(True)["stop_kind"], "teacher_ranked")

    def test_fallback_stops_never_enter_a4(self):
        from verlx_harness.kd import dataset as D
        e = pool_row(gen_row("p1", 1))
        e["example_id"] = "x"
        for teacher, ok in ((True, True), (False, False)):
            cands = TM.candidate_stops(e["ids"], 4, 16, [NL], 2)
            q = {str(t): (0.5 if teacher else None) for t in cands}
            rec = TM.StopRecord("x", "p1", TM.ids_sha(e["ids"]), "s", 16, "natural", cands, q, list(cands))
            from verlx_harness.kd.sandbox import VerifyResult
            ans = {t: [8, 3] for t in cands}
            ver = {t: VerifyResult("p1", True, "success", "a", "t", "r", "e") for t in cands}
            d2, rec = TM.resolve_stop(e, rec, ans, ver, TM.LeakageGuard({}), lambda ids: "", close_ids=[5],
                                      end_ids=[3], sequential=False)
            if ok:
                D.build_matched_arms([e], [e], {"x": d2}, {"x": rec})
            else:
                with self.assertRaisesRegex(D.DataError, "not teacher-selected"):
                    D.build_matched_arms([e], [e], {"x": d2}, {"x": rec})
            forged = dict(d2, stop_label_source="teacher_selected_verified")
            if not ok:
                with self.assertRaisesRegex(D.DataError, "not teacher-selected"):
                    D.build_matched_arms([e], [e], {"x": forged}, {"x": rec})


# <class>: removed in the portfolio export (needs material not exported; see PROVENANCE.md)


# <class>: removed in the portfolio export (needs material not exported; see PROVENANCE.md)


# <class>: removed in the portfolio export (needs material not exported; see PROVENANCE.md)


if __name__ == "__main__":
    unittest.main()
