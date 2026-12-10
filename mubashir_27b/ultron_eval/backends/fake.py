"""Deterministic fake model for CPU validation of the whole pipeline.

Each item's behaviour is drawn once from ``mix`` with a seed derived from (fake seed, item_id),
so it is independent of batch size, ordering, sharding and resumption. ``planned_outcome``
exposes that draw, which lets tests check every score against the intended ground truth.

Outcomes:
  correct            the gold answer, wrapped in some reasoning prose (and <think> when thinking)
  incorrect          a well-formed but wrong answer (parses; must score 0 with parse_status ok)
  malformed          marker present, answer unparseable
  no_marker          a correct answer without the FINAL ANSWER marker (strict 0, lenient 1)
  truncated          the correct response cut in half, finish_reason "length"
  thinking_unclosed  stopped inside <think>, finish_reason "length" (no answer)
  empty              empty text
  timeout            wall-clock limit hit; partial text returned
  error_transient    infrastructure error on attempt 1, correct afterwards
  error_persistent   infrastructure error on every attempt

Simulated interruptions come from the environment, not the model config, because a real
interruption is external to the experiment (and a resumed run must not crash again):
  ULTRON_FAKE_CRASH_AT=<item_id>      os._exit(137) when that item is in a batch (like SIGKILL)
  ULTRON_FAKE_INTERRUPT_AT=<item_id>  raise KeyboardInterrupt (like Ctrl-C / SIGINT)
The fake reads gold to produce correct answers. Only test code should ever do that.
"""
import json
import os

from ..common import rng_for, weighted_choice
from . import Backend, Generation

OUTCOMES = ("correct", "incorrect", "malformed", "no_marker", "truncated", "thinking_unclosed",
            "empty", "timeout", "error_transient", "error_persistent")


def wrong_answer(task, problem, gold):
    """A well-formed answer that is guaranteed wrong (gold solutions are unique / optimal)."""
    if task == "logic.zebra":
        grid = json.loads(json.dumps(gold["grid"]))
        cat = sorted(problem["attributes"])[0]
        grid["1"][cat], grid["2"][cat] = grid["2"][cat], grid["1"][cat]
        return "FINAL ANSWER:\n" + json.dumps(grid, sort_keys=True)
    if task == "logic.knights":
        roles = dict(gold["roles"])
        first = problem["people"][0]
        roles[first] = "knave" if roles[first] == "knight" else "knight"
        return "FINAL ANSWER:\n" + json.dumps(roles, sort_keys=True)
    if task.startswith("planning.blocksworld"):
        # A strict prefix of an optimal plan cannot reach the goal.
        return "FINAL ANSWER:\n" + "\n".join(gold["reference_plan"][:-1])
    # B5C tasks: a well-formed answer that cannot be correct (no tool call, no code, null answer)
    return "FINAL ANSWER:\n" + json.dumps({"answer": "fake-wrong", "status": "answered", "label": "SUPPORTED",
                                            "citations": [999]})


class FakeBackend(Backend):
    kind = "fake"

    def __init__(self, model_cfg, gen_cfg, context):
        super().__init__(model_cfg, gen_cfg, context)
        cfg = model_cfg["fake"]
        bad = set(cfg["mix"]) - set(OUTCOMES)
        if bad:
            raise ValueError(f"unknown fake outcomes {sorted(bad)}")
        self.seed = cfg["seed"]
        self.mix = sorted((k, float(w)) for k, w in cfg["mix"].items() if w > 0)
        self.thinking = bool(gen_cfg.get("enable_thinking"))
        suite, items = context["suite"], context["items"]
        self.items = {i["item_id"]: i for i in items}
        full = suite.items(context["split"], sorted({i["task"] for i in items}), context["variants"])
        gold = suite.gold(context["split"], full, variants=context["variants"], self_check=False)
        self.gold = {iid: gold[iid] for iid in self.items}
        self.calls = 0

    def planned_outcome(self, item_id):
        return weighted_choice(rng_for(self.seed, "outcome", item_id), self.mix)

    def _correct(self, item):
        from ..tasks import TASKS
        g = TASKS[item["task"]].gold_response
        if g is None:                    # e.g. IFEval: no canonical response exists
            return "This response was produced by the fake backend."
        answer = g(item["problem"], self.gold[item["item_id"]])
        prose = "Working through the constraints one at a time.\n\n"
        if self.thinking:
            return f"<think>\n{prose}</think>\n\nHere is my answer.\n{answer}"
        return prose + answer

    def _one(self, req):
        item, outcome = self.items[req.item_id], self.planned_outcome(req.item_id)
        if outcome == "error_transient" and req.attempt > 1:
            outcome = "correct"
        good = self._correct(item)
        reason, text, err = "stop", None, None
        if outcome == "correct":
            text = good
        elif outcome == "incorrect":
            text = wrong_answer(item["task"], item["problem"], self.gold[req.item_id])
        elif outcome == "malformed":
            text = "FINAL ANSWER:\n{\"1\": [unbalanced" if item["task"].startswith("logic") \
                else "FINAL ANSWER:\nmove block A onto B"
        elif outcome == "no_marker":
            text = good.replace("FINAL ANSWER:", "My answer is")
        elif outcome == "truncated":
            text, reason = good[: len(good) // 2], "length"
        elif outcome == "thinking_unclosed":
            text, reason = "<think>\nLet me consider every case. Case 1:", "length"
        elif outcome == "empty":
            text = ""
        elif outcome == "timeout":
            text, reason = good[: len(good) // 3], "timeout"
        else:  # error_transient (first attempt) / error_persistent
            reason, err = "error", "SimulatedBackendError: CUDA out of memory (fake)"
        return Generation(
            item_id=req.item_id, finish_reason=reason, text=text, error=err,
            n_prompt_tokens=len(req.prompt.split()),
            n_output_tokens=None if text is None else len(text.split()))

    def generate(self, requests):
        self.calls += 1
        ids = {r.item_id for r in requests}
        if os.environ.get("ULTRON_FAKE_CRASH_AT") in ids:
            os._exit(137)
        if os.environ.get("ULTRON_FAKE_INTERRUPT_AT") in ids:
            raise KeyboardInterrupt("simulated interruption")
        return [self._one(r) for r in requests]
