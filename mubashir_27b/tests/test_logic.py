import copy
import itertools
import json
import unittest

from ultron_eval.generators import knights, zebra
from ultron_eval.scorers import extract as ex
from ultron_eval.scorers.logic import (knights_consistent, score_knights, score_zebra,
                                        zebra_clue_holds)


def brute_force_zebra(problem, limit=3):
    """Enumerate every grid and test clues with the scorer's (independent) clue semantics."""
    n, attrs = problem["houses"], problem["attributes"]
    cats = sorted(attrs)
    sols = []
    for perms in itertools.product(*[list(itertools.permutations(attrs[c])) for c in cats]):
        grid = {h + 1: {c: perms[ci][h].lower() for ci, c in enumerate(cats)} for h in range(n)}
        if all(zebra_clue_holds(cl, grid) for cl in problem["clues"]):
            sols.append(grid)
            if len(sols) >= limit:
                break
    return sols


def gold_grid(gold):
    return {int(h): {c: v.lower() for c, v in row.items()} for h, row in gold["grid"].items()}


class TestZebraGenerator(unittest.TestCase):
    def test_deterministic(self):
        a = zebra.generate(("t", 1), 4, 4)
        b = zebra.generate(("t", 1), 4, 4)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertNotEqual(a, zebra.generate(("t", 2), 4, 4))

    def test_unique_by_independent_brute_force(self):
        for n, k in [(3, 3), (3, 4), (4, 3)]:
            for s in range(6):
                problem, gold = zebra.generate(("bf", n, k, s), n, k)
                sols = brute_force_zebra(problem)
                self.assertEqual(len(sols), 1, (n, k, s))
                self.assertEqual(sols[0], gold_grid(gold))

    def test_gold_satisfies_all_clues_at_every_level(self):
        for n, k in [(4, 4), (4, 5), (5, 5)]:
            problem, gold = zebra.generate(("sat", n, k), n, k)
            g = gold_grid(gold)
            self.assertTrue(all(zebra_clue_holds(cl, g) for cl in problem["clues"]))
            self.assertEqual(zebra.count_solutions(n, problem["attributes"], problem["clues"]), 1)

    def test_clue_set_is_minimal(self):
        problem, _ = zebra.generate(("min",), 4, 4)
        for i in range(len(problem["clues"])):
            fewer = problem["clues"][:i] + problem["clues"][i + 1:]
            self.assertEqual(zebra.count_solutions(4, problem["attributes"], fewer), 2)

    def test_prompt_lists_values_alphabetically_not_in_solution_order(self):
        problem, gold = zebra.generate(("leak",), 4, 4)
        for c, vals in problem["attributes"].items():
            self.assertEqual(vals, sorted(vals))
        self.assertNotIn(json.dumps(gold["grid"]), zebra.render_prompt(problem))

    def test_variant_is_same_puzzle_with_new_surface(self):
        problem, gold = zebra.generate(("var",), 3, 4)
        vp, vg = zebra.make_variant(problem, gold, ("var", "v1"))
        self.assertTrue(set(vp["attributes"]["name"]).isdisjoint(problem["attributes"]["name"]))
        sols = brute_force_zebra(vp)
        self.assertEqual(len(sols), 1)
        self.assertEqual(sols[0], gold_grid(vg))
        back = {h: {c: vp["renamed_from"].get(v, v) if c == "name" else v for c, v in row.items()}
                for h, row in vg["grid"].items()}
        self.assertEqual(back, gold["grid"])


class TestZebraScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem, cls.gold = zebra.generate(("score",), 4, 4)

    def score(self, text):
        return score_zebra(self.problem, self.gold, text)

    def test_gold_scores_one(self):
        r = self.score(zebra.gold_response(self.problem, self.gold))
        self.assertEqual((r["score"], r["partial"], r["constraints_ok"], r["parse_status"]),
                         (1.0, 1.0, 1.0, ex.OK))

    def test_case_and_whitespace_insensitive_values(self):
        grid = {h: {c: "  " + v.upper() for c, v in row.items()} for h, row in self.gold["grid"].items()}
        self.assertEqual(self.score("FINAL ANSWER:\n" + json.dumps(grid))["score"], 1.0)

    def test_one_swap_is_wrong_with_partial_credit(self):
        grid = copy.deepcopy(self.gold["grid"])
        grid["1"]["name"], grid["2"]["name"] = grid["2"]["name"], grid["1"]["name"]
        r = self.score("FINAL ANSWER:\n" + json.dumps(grid))
        self.assertEqual(r["score"], 0.0)
        self.assertAlmostEqual(r["partial"], 14 / 16)
        self.assertLess(r["constraints_ok"], 1.0)

    def test_house_keys_wrong_shape(self):
        grid = {f"House {h}": row for h, row in self.gold["grid"].items()}
        r = self.score("FINAL ANSWER:\n" + json.dumps(grid))
        self.assertEqual((r["score"], r["parse_status"]), (0.0, ex.SCHEMA_ERROR))
        self.assertEqual(r["lenient_score"], 1.0)

    def test_missing_house_and_extra_attribute_fail_strict(self):
        grid = copy.deepcopy(self.gold["grid"])
        del grid["4"]
        self.assertEqual(self.score("FINAL ANSWER:\n" + json.dumps(grid))["parse_status"], ex.SCHEMA_ERROR)
        grid = copy.deepcopy(self.gold["grid"])
        grid["1"]["mood"] = "happy"
        self.assertEqual(self.score("FINAL ANSWER:\n" + json.dumps(grid))["parse_status"], ex.SCHEMA_ERROR)

    def test_no_marker(self):
        r = self.score(json.dumps(self.gold["grid"]))
        self.assertEqual((r["score"], r["parse_status"], r["lenient_score"]), (0.0, ex.NO_MARKER, 1.0))

    def test_garbage(self):
        for text in ["", "I don't know.", "FINAL ANSWER: [1, 2, 3]", "FINAL ANSWER: {not json"]:
            r = self.score(text)
            self.assertEqual(r["score"], 0.0)
            self.assertNotEqual(r["parse_status"], ex.OK)

    def test_duplicate_values_cannot_satisfy_everything(self):
        name = self.gold["grid"]["1"]["name"]
        grid = {h: dict(row, name=name) for h, row in self.gold["grid"].items()}
        r = self.score("FINAL ANSWER:\n" + json.dumps(grid))
        self.assertEqual(r["score"], 0.0)


class TestKnights(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(knights.generate(("k", 1), 4), knights.generate(("k", 1), 4))

    def test_unique_by_independent_evaluator(self):
        for n in (2, 3, 4, 5, 6):
            for s in range(10):
                problem, gold = knights.generate(("ku", n, s), n)
                consistent = [r for r in itertools.product(("knight", "knave"), repeat=n)
                              if knights_consistent(problem, list(r)) == 1.0]
                self.assertEqual(consistent, [tuple(gold["roles"][p] for p in problem["people"])])

    def test_variant(self):
        problem, gold = knights.generate(("kv",), 5)
        vp, vg = knights.make_variant(problem, gold, ("kv", 1))
        self.assertTrue(set(vp["people"]).isdisjoint(problem["people"]))
        self.assertEqual(knights_consistent(vp, [vg["roles"][p] for p in vp["people"]]), 1.0)
        self.assertEqual({vp["renamed_from"][k]: v for k, v in vg["roles"].items()}, gold["roles"])

    def test_scorer(self):
        problem, gold = knights.generate(("ks",), 4)
        self.assertEqual(score_knights(problem, gold, knights.gold_response(problem, gold))["score"], 1.0)
        flipped = {k: ("knave" if v == "knight" else "knight") for k, v in gold["roles"].items()}
        r = score_knights(problem, gold, "FINAL ANSWER: " + json.dumps(flipped))
        self.assertEqual((r["score"], r["partial"]), (0.0, 0.0))
        r = score_knights(problem, gold, "FINAL ANSWER: " + json.dumps(dict(gold["roles"], **{problem["people"][0]: "liar"})))
        self.assertEqual(r["parse_status"], ex.SCHEMA_ERROR)
        lenient = {k: f"{v.capitalize()}!" for k, v in gold["roles"].items()}
        r = score_knights(problem, gold, "So: " + json.dumps(lenient))
        self.assertEqual((r["score"], r["lenient_score"]), (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
