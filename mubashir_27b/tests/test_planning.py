import unittest

from ultron_eval.generators import blocksworld as bw
from ultron_eval.scorers import extract as ex
from ultron_eval.scorers.planning import initial_facts, operator, score_blocksworld


def strips_optimal_length(state, goal, blocks, max_depth=12):
    """Iterative-deepening search over the STRIPS simulator (independent of the generator BFS)."""
    goal = {("on", a, b) for a, b in goal}
    actions = ([("pickup", (x,)) for x in blocks] + [("putdown", (x,)) for x in blocks]
               + [(n, (x, y)) for n in ("stack", "unstack") for x in blocks for y in blocks if x != y])

    def dfs(facts, depth):
        if goal <= facts:
            return True
        if depth == 0:
            return False
        for name, args in actions:
            pre, dele, add = operator(name, args)
            if pre <= facts and dfs((facts - dele) | add, depth - 1):
                return True
        return False

    start = frozenset(initial_facts(state))
    for d in range(max_depth + 1):
        if dfs(start, d):
            return d
    return None


class TestGenerator(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(bw.generate(("b", 1), 5), bw.generate(("b", 1), 5))
        self.assertEqual(bw.generate_recovery(("r", 1), 5), bw.generate_recovery(("r", 1), 5))

    def test_reference_plans_valid_at_every_size(self):
        for n in range(3, 8):
            for s in range(3):
                problem, gold = bw.generate(("v", n, s), n)
                r = score_blocksworld(problem, gold, bw.gold_response(problem, gold))
                self.assertEqual((r["score"], r["optimal"]), (1.0, True), (n, s))
                self.assertGreaterEqual(gold["optimal_length"], n)

    def test_bfs_optimum_matches_independent_search(self):
        for n in (3, 4):
            for s in range(4):
                problem, gold = bw.generate(("opt", n, s), n)
                self.assertEqual(strips_optimal_length(problem["init"], problem["goal"], problem["blocks"]),
                                 gold["optimal_length"])

    def test_recovery_state_follows_from_history_and_failure(self):
        for s in range(5):
            problem, gold = bw.generate_recovery(("rec", s), 6)
            state = bw.canon(problem["init"]["towers"], problem["init"]["holding"])
            for a in problem["executed"]:
                state = bw.apply(state, a)
            held = problem["failed_action"][len("stack("):].split(",")[0]
            self.assertEqual(state[1], held)
            self.assertEqual(bw.canon(list(state[0]) + [(held,)]),
                             bw.canon(problem["current"]["towers"], problem["current"]["holding"]))
            r = score_blocksworld(problem, gold, bw.gold_response(problem, gold))
            self.assertEqual(r["score"], 1.0)
            self.assertFalse(r["stale_replay"])

    def test_prompt_does_not_contain_reference_plan(self):
        problem, gold = bw.generate(("leak",), 6)
        self.assertNotIn("\n".join(gold["reference_plan"]), bw.render_prompt(problem))


class TestScorer(unittest.TestCase):
    # A on B, C on table; goal: B on A.  Optimal: unstack(A,B) putdown(A) pickup(B) stack(B,A)
    P = {"blocks": ["A", "B", "C"], "init": {"towers": [["B", "A"], ["C"]], "holding": None},
         "goal": [["B", "A"]]}
    G = {"optimal_length": 4, "reference_plan": ["unstack(A,B)", "putdown(A)", "pickup(B)", "stack(B,A)"]}

    def score(self, text, problem=None):
        return score_blocksworld(problem or self.P, self.G, text)

    def test_optimal(self):
        r = self.score("FINAL ANSWER:\nunstack(A,B)\nputdown(A)\npickup(B)\nstack(B,A)")
        self.assertEqual((r["score"], r["optimal"], r["parse_status"]), (1.0, True, ex.OK))

    def test_valid_but_suboptimal_still_scores(self):
        r = self.score("FINAL ANSWER:\nunstack(A,B)\nstack(A,C)\nunstack(A,C)\nputdown(A)\npickup(B)\nstack(B,A)")
        self.assertEqual((r["score"], r["optimal"], r["plan_length"]), (1.0, False, 6))

    def test_illegal_move_reaching_goal_fails(self):
        # pickup(B) while A is on B: B is not clear
        r = self.score("FINAL ANSWER:\npickup(B)\nstack(B,A)")
        self.assertEqual((r["score"], r["first_failure"]), (0.0, 0))
        # stack without holding
        r = self.score("FINAL ANSWER:\nunstack(A,B)\nputdown(A)\nstack(B,A)")
        self.assertEqual((r["score"], r["first_failure"]), (0.0, 2))

    def test_goal_not_reached(self):
        r = self.score("FINAL ANSWER:\nunstack(A,B)\nputdown(A)")
        self.assertEqual((r["score"], r["goal_reached"], r["first_failure"]), (0.0, False, None))

    def test_unknown_and_self_referential_blocks(self):
        self.assertEqual(self.score("FINAL ANSWER:\nunstack(A,B)\nstack(A,Z)")["first_failure"], 1)
        self.assertEqual(self.score("FINAL ANSWER:\nunstack(A,B)\nstack(A,A)")["first_failure"], 1)

    def test_wrong_arity_and_prose_fail_strict(self):
        for text in ["FINAL ANSWER:\nunstack(A)\nputdown(A)", "FINAL ANSWER:\n1. unstack(A,B)\n2. putdown(A)",
                     "FINAL ANSWER:\nFirst unstack(A,B) then putdown(A)"]:
            self.assertEqual(self.score(text)["parse_status"], ex.PARSE_ERROR, text)

    def test_numbered_list_is_lenient_only(self):
        r = self.score("FINAL ANSWER:\n1. unstack(A,B)\n2. putdown(A)\n3. pickup(B)\n4. stack(B,A)")
        self.assertEqual((r["score"], r["lenient_score"]), (0.0, 1.0))

    def test_case_spacing_and_fence_tolerated(self):
        r = self.score("FINAL ANSWER:\n```\nUnstack( a , b )\nPUTDOWN(a)\npickup(b)\nstack(b,a)\n```")
        self.assertEqual(r["score"], 1.0)

    def test_empty_plan(self):
        r = self.score("FINAL ANSWER:\n")
        self.assertEqual((r["score"], r["parse_status"]), (0.0, ex.PARSE_ERROR))

    def test_recovery_stale_replay_detected_and_fails(self):
        problem, gold = bw.generate_recovery(("stale",), 5)
        r = score_blocksworld(problem, gold, "FINAL ANSWER:\n" + "\n".join(problem["stale_suffix"]))
        self.assertEqual((r["score"], r["stale_replay"]), (0.0, True))


if __name__ == "__main__":
    unittest.main()
