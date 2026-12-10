from ..schema import GradeOutcome
from . import register
from .hardening import check_cap


@register("reasoning", "2")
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
            type(payload["answer"]) is not str
            or type(hidden["answer"]) is not str
        ):
            return GradeOutcome(terminal="malformed")

        # Spec B audit: the key is a str and the answer is type-checked as str
        # above, so the normalised str == str below is already strict.
        answer = payload["answer"].strip().lower()
        key = hidden["answer"].strip().lower()
        return GradeOutcome(
            terminal="success" if answer == key else "failure"
        )
    except Exception:
        return GradeOutcome(terminal="malformed")
