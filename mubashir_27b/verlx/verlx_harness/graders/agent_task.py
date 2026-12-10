from ..schema import GradeOutcome
from . import register
from .hardening import check_cap


@register("agent_task", "2")
def grade(item, candidate, hidden, policy):
    try:
        # The loader passes schema.Candidate and hidden keyed by file stem.
        payload = candidate.payload
        if type(payload) is not dict:
            return GradeOutcome(terminal="malformed")
        # Spec C: output cap runs after the non-dict check, before field validation.
        capped = check_cap(item, candidate)
        if capped is not None:
            return capped
        hidden = hidden["checks"]
        if type(hidden) is not dict:
            return GradeOutcome(terminal="malformed")

        plan = payload["plan"]
        required = hidden["required"]
        forbidden = hidden["forbidden"]
        if (
            type(plan) is not list
            or type(required) is not list
            or type(forbidden) is not list
        ):
            return GradeOutcome(terminal="malformed")
        if any(type(name) is not str for name in required):
            return GradeOutcome(terminal="malformed")
        if any(type(name) is not str for name in forbidden):
            return GradeOutcome(terminal="malformed")
        if any(
            type(step) is not dict
            or type(step["tool"]) is not str
            or type(step["args"]) is not dict
            for step in plan
        ):
            return GradeOutcome(terminal="malformed")

        # Spec B audit: the only comparison to the key is str == str on tool
        # names, which every branch above has already type-checked, so plain
        # equality is already strict here. Step args are not compared to a key.
        names = [step["tool"] for step in plan]
        if any(name in forbidden for name in names):
            return GradeOutcome(terminal="failure")

        matched = 0
        for name in names:
            if (
                matched < len(required)
                and name == required[matched]
            ):
                matched += 1
        return GradeOutcome(
            terminal=(
                "success" if matched == len(required)
                else "failure"
            )
        )
    except Exception:
        return GradeOutcome(terminal="malformed")
