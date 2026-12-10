"""Task registry: how each benchmark task is generated, rendered and scored."""
from dataclasses import dataclass
from typing import Callable, Optional

from .generators import blocksworld, knights, zebra
from .scorers.logic import score_knights, score_zebra
from .scorers.planning import score_blocksworld


@dataclass(frozen=True)
class Task:
    family: str
    subcapability: str
    generate: Callable          # (seed_parts, **params) -> (problem, gold)
    render: Callable            # problem -> prompt text
    gold_response: Callable     # (problem, gold) -> a response that must score 1.0
    score: Callable             # (problem, gold, response) -> metrics dict
    structure_key: Callable     # problem -> object used for duplicate detection
    generator_version: str
    prompt_version: str
    make_variant: Optional[Callable] = None
    tools: Optional[Callable] = None        # problem -> native tool list (B5C tool use)
    gold_check: Optional[Callable] = None   # (problem, gold) -> bool, used by suite.py (B5C tasks)


TASKS = {
    "logic.zebra": Task(
        "A_reasoning", "multi_step_logic", zebra.generate, zebra.render_prompt,
        zebra.gold_response, score_zebra, lambda p: p["clues"],
        zebra.GENERATOR_VERSION, zebra.PROMPT_VERSION, zebra.make_variant),
    "logic.knights": Task(
        "A_reasoning", "multi_step_logic", knights.generate, knights.render_prompt,
        knights.gold_response, score_knights, lambda p: p["statements"],
        knights.GENERATOR_VERSION, knights.PROMPT_VERSION, knights.make_variant),
    "planning.blocksworld": Task(
        "C_planning", "multi_step_planning", blocksworld.generate, blocksworld.render_prompt,
        blocksworld.gold_response, score_blocksworld, lambda p: [p["init"], p["goal"]],
        blocksworld.GENERATOR_VERSION, blocksworld.PROMPT_VERSION),
    "planning.blocksworld_recovery": Task(
        "C_planning", "recovery_planning", blocksworld.generate_recovery, blocksworld.render_prompt,
        blocksworld.gold_response, score_blocksworld,
        lambda p: [p["init"], p["goal"], p["executed"], p["current"]],
        blocksworld.GENERATOR_VERSION, blocksworld.PROMPT_VERSION),
}


from .tasks_b5c import register as _register_b5c  # noqa: E402  (B5C tasks; B1 tasks unchanged)

_register_b5c(TASKS, Task)


def score_item(item, gold_record, response):
    return TASKS[item["task"]].score(item["problem"], gold_record["gold"], response)
