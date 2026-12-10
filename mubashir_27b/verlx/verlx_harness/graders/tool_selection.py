from ..schema import GradeOutcome
from . import register
from .hardening import check_cap, strict_equal


@register("tool_selection", "2")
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
        if (
            type(payload["tool"]) is not str
            or type(payload["args"]) is not dict
            or type(hidden["tool"]) is not str
            or type(hidden["args"]) is not dict
        ):
            return GradeOutcome(terminal="malformed")

        # Spec B: typed recursive equality, so True, 1 and 1.0 never match.
        matches = (
            payload["tool"] == hidden["tool"]
            and strict_equal(payload["args"], hidden["args"])
        )
        return GradeOutcome(
            terminal="success" if matches else "failure"
        )
    except Exception:
        return GradeOutcome(terminal="malformed")
