"""Phase 5.6: deterministic data loading. The same manifest / row set gives the same selection, the same training
order and the same scoring batches whatever order the input file (or the filesystem) lists them in; a reordered
training file is detected by the arm manifest's content hash (examples_sha256 is order-sensitive by design)."""
import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from verlx_harness.kd import dataset as D

_WHY = None
try:
    import torch
    from transformers import Qwen4ExpTextConfig  # noqa: F401
    from verlx_harness.kd import scorestore as S, teacher as T
    from tests import kd_fixtures as FX
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


def pool(n=30):
    return [{"example_id": f"e{i:03d}", "problem_id": f"p{i // 3}", "split": "train", "ids": [1, 2, 3, i % 7 + 4],
             "score_from": 2, "seq_ids_sha256": f"h{i}"} for i in range(n)]


class Selection(unittest.TestCase):
    def test_select_is_independent_of_input_order_and_key_order(self):
        base = D.select_examples(pool(), 8, per_problem=2, seed=4)
        for s in range(5):
            p = pool()
            random.Random(s).shuffle(p)
            p = [dict(reversed(list(e.items()))) for e in p]                  # key order of each row reversed too
            self.assertEqual([e["example_id"] for e in D.select_examples(p, 8, per_problem=2, seed=4)],
                             [e["example_id"] for e in base])
        self.assertNotEqual([e["example_id"] for e in D.select_examples(pool(), 8, per_problem=2, seed=5)],
                            [e["example_id"] for e in base])
        self.assertEqual(D.pool_sha256(pool()), D.pool_sha256(list(reversed(pool()))))

    def test_training_order_is_bound_by_the_arm_manifest(self):
        sel = D.select_examples(pool(), 6, seed=1)
        h = D.examples_sha256(sel)
        self.assertEqual(h, D.examples_sha256(json.loads(json.dumps(sel))))     # JSON round trip: same order, same hash
        self.assertNotEqual(h, D.examples_sha256(list(reversed(sel))))          # reordered training file: detected

    def test_matched_arms_identical_for_permuted_pools(self):
        class Rec:
            t_star, q_T, record_sha256 = None, {}, "r"
        sel = D.select_examples(pool(), 6, seed=2)
        d2 = {e["example_id"]: e for e in sel}
        recs = {e["example_id"]: Rec() for e in sel}
        a = D.build_matched_arms(sel, pool(), d2, recs)
        p = pool()
        random.Random(9).shuffle(p)
        b = D.build_matched_arms(D.select_examples(p, 6, seed=2), p, d2, recs)
        self.assertEqual({k: v[1] for k, v in a.items()}, {k: v[1] for k, v in b.items()})


@unittest.skipUnless(HAVE, "transformers with qwen4_exp not installed: " + str(_WHY))
class ScoringBatches(unittest.TestCase):
    def test_super_and_micro_batches_do_not_depend_on_file_order(self):
        root, _, _ = FX.teacher_ckpt()
        teacher = T.StreamedTeacher(root, dtype=torch.float32)
        g = torch.Generator().manual_seed(2)
        seqs = [{"id": f"q{j}", "ids": [FX.BOS] + torch.randint(3, FX.VOCAB, (L - 1,), generator=g).tolist(),
                 "score_from": 5} for j, L in enumerate((30, 30, 30, 24, 24, 41))]       # equal-length ties
        ctx = []
        for order in (seqs, list(reversed(seqs)), [seqs[i] for i in (3, 0, 5, 1, 4, 2)]):
            d = Path(tempfile.mkdtemp(prefix="kd-detload-"))
            self.addCleanup(shutil.rmtree, d, True)
            st = S.ScoreStore(d, S.run_manifest(teacher, order, k=8, close_id=FX.CLOSE, code_commit="t"))
            summ = S.run_scoring(teacher, order, st, FX.CLOSE, super_batch_tokens=70, micro_batch_tokens=64,
                                 log=lambda m: None)
            st.close()
            led = [json.loads(x) for x in (d / "done.jsonl").read_text().splitlines()]
            ctx.append(([(e["id"], e["batch_context"], e["content_sha256"]) for e in led],
                        [(p["sequences"], p["tokens"]) for p in summ["passes"]]))
        self.assertEqual(ctx[0], ctx[1])
        self.assertEqual(ctx[0], ctx[2])


if __name__ == "__main__":
    unittest.main()
