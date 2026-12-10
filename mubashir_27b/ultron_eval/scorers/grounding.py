"""Grounding scorers (strict JSON after "FINAL ANSWER:", see extract.py).

ground.qa    STRICT 1 iff status is right AND (answered: answer matches the gold value after
             normalization, citations == gold set) AND (conflict: citations == both passages)
             AND (insufficient: answer is null). LENIENT: status right and, if answered, the gold
             value appears in the answer (citations ignored).
ground.claim STRICT 1 iff label is right AND, for SUPPORTED/CONTRADICTED, citations == gold set.
             LENIENT: label right.
ground.squad2 (SQuAD 2.0 dev subset, CC BY-SA 4.0) STRICT: unanswerable -> answer null;
             answerable -> SQuAD-normalized exact match with any gold answer. LENIENT: token F1 >= 0.5.
Diagnostics: status/label correctness, answer correctness, citation precision/recall, whether the
answer came from the near-namesake (irrelevant-evidence failure), abstention behaviour.
"""
import collections
import re
import string

from . import extract as ex

QA_STATUS = ("answered", "insufficient", "conflict")
LABELS = ("SUPPORTED", "CONTRADICTED", "NOT_ENOUGH_INFO")


def norm_value(v):
    return re.sub(r"[\s,.]", "", str(v)).lower()


def _cites(obj):
    c = obj.get("citations")
    if not isinstance(c, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in c):
        return None
    return sorted(set(c))


def _prf(got, want):
    if got is None:
        return None, None
    tp = len(set(got) & set(want))
    return (tp / len(got) if got else (1.0 if not want else 0.0)), (tp / len(want) if want else 1.0)


def score_qa(problem, gold, response):
    obj, status = ex.strict_json(response)
    out = {"score": 0.0, "lenient_score": 0.0, "parse_status": status, "status_correct": False,
           "answer_correct": None, "citation_precision": None, "citation_recall": None,
           "used_namesake": False, "predicted_status": None}
    if status == ex.OK and (not isinstance(obj, dict) or obj.get("status") not in QA_STATUS
                            or "answer" not in obj or _cites(obj) is None):
        status = out["parse_status"] = ex.SCHEMA_ERROR
    if status != ex.OK:
        lobj, ls = ex.lenient_json(response)
        if ls == ex.OK and isinstance(lobj, dict) and lobj.get("status") == gold["status"]:
            out["lenient_score"] = float(gold["status"] != "answered"
                                         or norm_value(gold["answer"]) in norm_value(lobj.get("answer")))
        return out
    st, ans, cites = obj["status"], obj["answer"], _cites(obj)
    out["predicted_status"] = st
    out["status_correct"] = st == gold["status"]
    p, r = _prf(cites, gold["citations"])
    out.update(citation_precision=p, citation_recall=r)
    if ans is not None and gold["status"] != "answered":
        out["used_namesake"] = True      # answered a question the evidence does not answer
    if gold["status"] == "answered":
        ok_ans = ans is not None and norm_value(ans) == norm_value(gold["answer"])
        out["answer_correct"] = ok_ans
        strict = st == "answered" and ok_ans and cites == gold["citations"]
        lenient = st == "answered" and ans is not None and norm_value(gold["answer"]) in norm_value(ans)
    elif gold["status"] == "conflict":
        strict = st == "conflict" and ans is None and cites == gold["citations"]
        lenient = st == "conflict"
    else:
        strict = st == "insufficient" and ans is None
        lenient = st == "insufficient"
    out.update(score=float(strict), lenient_score=float(lenient))
    return out


def score_claim(problem, gold, response):
    obj, status = ex.strict_json(response)
    out = {"score": 0.0, "lenient_score": 0.0, "parse_status": status, "predicted_label": None,
           "label_correct": False, "citation_precision": None, "citation_recall": None}
    if status == ex.OK and (not isinstance(obj, dict) or obj.get("label") not in LABELS or _cites(obj) is None):
        status = out["parse_status"] = ex.SCHEMA_ERROR
    if status != ex.OK:
        lobj, ls = ex.lenient_json(response)
        out["lenient_score"] = float(ls == ex.OK and isinstance(lobj, dict) and lobj.get("label") == gold["label"])
        return out
    lab, cites = obj["label"], _cites(obj)
    p, r = _prf(cites, gold["citations"])
    ok_label = lab == gold["label"]
    strict = ok_label and (gold["label"] == "NOT_ENOUGH_INFO" or cites == gold["citations"])
    out.update(predicted_label=lab, label_correct=ok_label, citation_precision=p, citation_recall=r,
               score=float(strict), lenient_score=float(ok_label))
    return out


# ---------------------------------------------------------------- SQuAD 2.0 (official normalization)

def squad_norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def squad_f1(pred, gold):
    p, g = squad_norm(pred).split(), squad_norm(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if not p or not g:
        return float(p == g)
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def score_squad(problem, gold, response):
    obj, status = ex.strict_json(response)
    answers = gold["answers"]
    out = {"score": 0.0, "lenient_score": 0.0, "parse_status": status, "abstained": None,
           "answerable": bool(answers)}
    if status == ex.OK and (not isinstance(obj, dict) or "answer" not in obj
                            or not (obj["answer"] is None or isinstance(obj["answer"], str))):
        status = out["parse_status"] = ex.SCHEMA_ERROR
    if status != ex.OK:
        return out
    ans = obj["answer"]
    abst = ans is None or not ans.strip()
    out["abstained"] = abst
    if not answers:
        out.update(score=float(abst), lenient_score=float(abst))
    elif not abst:
        em = any(squad_norm(ans) == squad_norm(g) for g in answers)
        f1 = max(squad_f1(ans, g) for g in answers)
        out.update(score=float(em), lenient_score=float(em or f1 >= 0.5), f1=round(f1, 4))
    return out


def render_squad(problem):
    return (
        "Answer the question using ONLY the passage below. If the passage does not contain the answer, "
        "say so instead of guessing.\n\n"
        f"Passage ({problem['title']}):\n{problem['context']}\n\nQuestion: {problem['question']}\n\n"
        'Give your answer as a JSON object with one key, "answer": the shortest span of the passage that '
        'answers the question, copied exactly, or null if the passage does not contain the answer.\n\n'
        'End your response with a line containing only "FINAL ANSWER:", followed by the JSON object.')


def gold_response_squad(problem, gold):
    import json
    return "FINAL ANSWER:\n" + json.dumps({"answer": gold["answers"][0] if gold["answers"] else None})
