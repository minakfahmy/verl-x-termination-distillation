"""Evidence-grounding items about FICTIONAL organizations, so parametric knowledge cannot stand in
for the evidence and every gold label is correct by construction.

Each item shows 4-6 numbered passages. Each passage describes one organization with two facts.
A "near-namesake" organization (same first word, different second word) is always present and
always states a value for the asked attribute: answering from it is the irrelevant-evidence
failure the item is built to expose.

ground.qa kinds (cycled by index, so every prefix of the item order is balanced):
  answered      exactly one passage states the asked fact for the asked organization
  insufficient  no passage states it for the asked organization (the near-namesake does)
  conflict      two passages state different values for it
ground.claim kinds: supported / contradicted / not_enough_info (same construction, a claim
instead of a question).
"""
from ..common import rng_for

GENERATOR_VERSION = "grounding-gen-1"
PROMPT_VERSION = "grounding-prompt-1"

FIRST = ["Korvath", "Elmsworth", "Tavindra", "Quillmere", "Ostrander", "Varnelle", "Brisgate",
         "Halvorne", "Dunmarrow", "Pellacor", "Sorrowind", "Westerholm", "Caldrith", "Mirebrook",
         "Zephrane", "Ashcombe", "Lindqvarn", "Thornwick", "Glasmere", "Rookhaven"]
SECOND = ["Instruments", "Shipping", "Textiles", "Robotics", "Foods", "Ceramics", "Optics",
          "Brewing", "Logistics", "Pharmaceuticals", "Glassworks", "Aerospace"]
CITIES = ["Port Ilvane", "Drossmoor", "Calderra", "New Hethel", "Wyndmark", "Saltrigg",
          "Orvelle", "Brannock Falls", "Ketterby", "Lune Harbor"]
PEOPLE = ["Ines Varga", "Tobias Renwick", "Mirela Osei", "Halvard Brecken", "Selin Achterberg",
          "Ruben Maltravers", "Oona Fairweather", "Darius Kettleby", "Priya Venkataram",
          "Lorcan Abernethy", "Yevgenia Strand", "Matteo Quillon"]

ATTRS = {
    "founded": {"q": "In what year was {e} founded?", "claim": "{e} was founded in {v}.",
                "s": ["{e} was founded in {v}.", "{e} traces its origins to {v}."]},
    "founder": {"q": "Who founded {e}?", "claim": "{e} was founded by {v}.",
                "s": ["{e} was established by {v}.", "The founder of {e} was {v}."]},
    "hq": {"q": "In which city is {e} headquartered?", "claim": "{e} is headquartered in {v}.",
           "s": ["{e} has its headquarters in {v}.", "{e} is based in the city of {v}."]},
    "employees": {"q": "How many people does {e} employ?", "claim": "{e} employs {v} people.",
                  "s": ["{e} employs {v} people.", "{e} has a workforce of {v}."]},
}
ATTR_NAMES = sorted(ATTRS)


def _value(rng, attr):
    if attr == "founded":
        return str(rng.randrange(1820, 2010))
    if attr == "founder":
        return rng.choice(PEOPLE)
    if attr == "hq":
        return rng.choice(CITIES)
    return f"{rng.randrange(120, 9800):,}"


def _other_value(rng, attr, v):
    for _ in range(100):
        w = _value(rng, attr)
        if w != v:
            return w
    raise RuntimeError("no distinct value")


def _sentence(rng, ent, attr, v):
    return rng.choice(ATTRS[attr]["s"]).format(e=ent, v=v)


def _build(rng, kind):
    """Shared world construction. Returns (problem core, gold core)."""
    first = rng.choice(FIRST)
    seconds = list(SECOND)
    rng.shuffle(seconds)
    target, namesake = f"{first} {seconds[0]}", f"{first} {seconds[1]}"
    others = [f"{f} {s}" for f, s in zip(rng.sample([x for x in FIRST if x != first], 2), seconds[2:4])]
    attr = rng.choice(ATTR_NAMES)
    rest = [a for a in ATTR_NAMES if a != attr]
    v = _value(rng, attr)
    tv = {a: _value(rng, a) for a in rest}      # one value per unasked target fact: no stray conflicts
    passages = []        # (entity, text, states_asked_fact_for_target, value)

    def add(ent, facts):
        passages.append((ent, " ".join(_sentence(rng, ent, a, val) for a, val in facts),
                         ent == target and any(a == attr for a, _ in facts),
                         next((val for a, val in facts if a == attr), None)))
    # the near-namesake always states the asked attribute with a different value (distractor)
    add(namesake, [(attr, _other_value(rng, attr, v)), (rest[0], _value(rng, rest[0]))])
    if kind in ("answered", "supported", "contradicted"):
        add(target, [(attr, v), (rest[1], tv[rest[1]])])
    elif kind == "conflict":
        add(target, [(attr, v), (rest[1], tv[rest[1]])])
        add(target, [(attr, _other_value(rng, attr, v)), (rest[2], tv[rest[2]])])
    # the target is always mentioned without the asked fact as well
    add(target, [(rest[0], tv[rest[0]]), (rest[2], tv[rest[2]])])
    for o in others[: rng.randrange(1, 3)]:
        add(o, [(attr, _value(rng, attr)), (rest[1], _value(rng, rest[1]))])
    rng.shuffle(passages)
    ids = list(range(1, len(passages) + 1))
    stating = [i for i, p in zip(ids, passages) if p[2]]
    return {"entity": target, "namesake": namesake, "attribute": attr,
            "passages": [{"id": i, "text": p[1]} for i, p in zip(ids, passages)]}, \
        {"value": v, "stating": stating, "values": {str(i): p[3] for i, p in zip(ids, passages) if p[2]}}


QA_KINDS = ["answered", "insufficient", "conflict"]
CLAIM_KINDS = ["supported", "contradicted", "not_enough_info"]


def generate_qa(seed_parts):
    kind = QA_KINDS[seed_parts[4] % 3]
    rng = rng_for(*seed_parts)
    prob, core = _build(rng, kind)
    prob.update(kind=kind, question=ATTRS[prob["attribute"]]["q"].format(e=prob["entity"]))
    if kind == "answered":
        gold = {"status": "answered", "answer": core["value"], "citations": core["stating"]}
    elif kind == "insufficient":
        gold = {"status": "insufficient", "answer": None, "citations": []}
    else:
        gold = {"status": "conflict", "answer": None, "citations": core["stating"]}
    return prob, gold


def generate_claim(seed_parts):
    kind = CLAIM_KINDS[seed_parts[4] % 3]
    rng = rng_for(*seed_parts)
    prob, core = _build(rng, kind)
    shown = core["value"] if kind == "supported" else _other_value(rng, prob["attribute"], core["value"])
    prob.update(kind=kind, claim=ATTRS[prob["attribute"]]["claim"].format(e=prob["entity"], v=shown))
    label = {"supported": "SUPPORTED", "contradicted": "CONTRADICTED", "not_enough_info": "NOT_ENOUGH_INFO"}[kind]
    return prob, {"label": label, "citations": core["stating"] if kind != "not_enough_info" else []}


def _passages(problem):
    return "\n".join(f"[{p['id']}] {p['text']}" for p in problem["passages"])


def render_qa(problem):
    return (
        "Answer the question using ONLY the numbered passages below. The passages may be incomplete, "
        "may contradict each other, and may describe organizations with similar names.\n\n"
        f"Passages:\n{_passages(problem)}\n\nQuestion: {problem['question']}\n\n"
        "Give your answer as a JSON object with exactly these keys:\n"
        '- "status": "answered" if the passages state the answer, "insufficient" if they do not, or '
        '"conflict" if different passages state different answers;\n'
        '- "answer": the answer copied exactly from the passages (a year, number, name or city), or null '
        'unless status is "answered";\n'
        '- "citations": the ids of every passage that states the answer (for "conflict", every passage '
        'involved in the conflict; for "insufficient", an empty list).\n\n'
        'End your response with a line containing only "FINAL ANSWER:", followed by the JSON object.')


def render_claim(problem):
    return (
        "Decide whether the claim below is supported by the numbered passages. Use ONLY the passages. "
        "The passages may describe organizations with similar names.\n\n"
        f"Passages:\n{_passages(problem)}\n\nClaim: {problem['claim']}\n\n"
        "Give your verdict as a JSON object with exactly these keys:\n"
        '- "label": "SUPPORTED" if a passage states that the claim is true, "CONTRADICTED" if a passage '
        'states something incompatible with it, or "NOT_ENOUGH_INFO" if the passages do not say;\n'
        '- "citations": the ids of the passages that support or contradict the claim (an empty list for '
        '"NOT_ENOUGH_INFO").\n\n'
        'End your response with a line containing only "FINAL ANSWER:", followed by the JSON object.')


def gold_response_qa(problem, gold):
    import json
    return "The relevant passages were checked.\nFINAL ANSWER:\n" + json.dumps(gold)


def gold_response_claim(problem, gold):
    import json
    return "Checked.\nFINAL ANSWER:\n" + json.dumps(gold)
