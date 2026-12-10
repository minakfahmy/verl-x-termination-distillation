"""IFEval (google/IFEval, Apache-2.0) constraint checkers, re-implemented with the stdlib from the
official instructions.py semantics, and the generated structured-output task.

Deviations from the official checker (pre-declared; reported, never hidden):
  - language:response_language needs langdetect (unavailable on Turing): prompts containing it
    are EXCLUDED from the suite.
  - change_case:english_capital / english_lowercase: official = isupper()/islower() AND langdetect
    says English. Here: isupper()/islower() only (APPROX).
  - length_constraints:number_sentences: official uses nltk's punkt splitter. Here: a regex
    splitter on . ! ? followed by whitespace/end (APPROX).
  - change_case:capital_word_frequency: official counts nltk word_tokenize tokens that are
    isupper(). Here: regex word tokens (APPROX).
  The analysis reports the primary metric and the same metric on prompts with only exact checkers.

STRICT (primary, IFEval "prompt-level strict"): every instruction of the prompt is satisfied by
the response (thinking removed). Instruction-level results are kept as diagnostics.
LENIENT: IFEval "loose" (also try the response without its first line, last line, both, and
without markdown asterisks).
"""
import json
import re

from . import extract as ex

APPROX = {"change_case:english_capital", "change_case:english_lowercase",
          "length_constraints:number_sentences", "change_case:capital_word_frequency"}
UNSUPPORTED = {"language:response_language"}


def _rel(count, n, relation):
    return count < n if relation == "less than" else count >= n


def _paragraphs_stars(v):
    parts = re.split(r"\s?\*\*\*\s?", v)
    return parts


def check(iid, kw, v):
    kw = {k: x for k, x in (kw or {}).items() if x is not None}
    if iid == "keywords:existence":
        return all(re.search(k, v, re.I) for k in kw["keywords"])
    if iid == "keywords:frequency":
        return _rel(len(re.findall(kw["keyword"], v, re.I)), kw["frequency"], kw["relation"])
    if iid == "keywords:forbidden_words":
        return not any(re.search(r"\b" + w + r"\b", v, re.I) for w in kw["forbidden_words"])
    if iid == "keywords:letter_frequency":
        return _rel(v.lower().count(kw["letter"].lower()), kw["let_frequency"], kw["let_relation"])
    if iid == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"(?<=[.!?])\s+", v.strip()) if s.strip()]
        return _rel(len(sents), kw["num_sentences"], kw["relation"])
    if iid == "length_constraints:number_paragraphs":
        parts = _paragraphs_stars(v)
        n = len(parts)
        for i, p in enumerate(parts):
            if not p.strip():
                if i == 0 or i == len(parts) - 1:
                    n -= 1
                else:
                    return False
        return n == kw["num_paragraphs"]
    if iid == "length_constraints:number_words":
        return _rel(len(re.findall(r"\w+", v)), kw["num_words"], kw["relation"])
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = re.split(r"\n\n", v)
        n = sum(1 for p in paras if p.strip())
        nth = kw["nth_paragraph"]
        if nth > n:
            return False
        para = paras[nth - 1].strip()
        if not para:
            return False
        word = para.split()[0].strip().lstrip("'").lstrip('"')
        first = ""
        for ch in word:
            if ch in {".", ",", "?", "!", "'", '"'}:
                break
            first += ch.lower()
        return n == kw["num_paragraphs"] and first == kw["first_word"]
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", v)) >= kw["num_placeholders"]
    if iid == "detectable_content:postscript":
        m = kw["postscript_marker"]
        if m == "P.P.S":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        elif m == "P.S.":
            pat = r"\s*p\.\s?s\..*$"
        else:
            pat = r"\s*" + m.lower() + r".*$"          # unescaped, as in the official checker
        return bool(re.findall(pat, v.lower(), re.M))
    if iid == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*\*[^\*].*$", v, re.M)) + len(re.findall(r"^\s*-.*$", v, re.M))
        return n == kw["num_bullets"]
    if iid == "detectable_format:constrained_response":
        return any(o in v.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if iid == "detectable_format:number_highlighted_sections":
        n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", v) if h.strip("*").strip())
        n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", v) if h.removeprefix("**").removesuffix("**").strip())
        return n >= kw["num_highlights"]
    if iid == "detectable_format:multiple_sections":
        sections = re.split(r"\s?" + kw["section_spliter"] + r"\s?\d+\s?", v)
        return len(sections) - 1 >= kw["num_sections"]
    if iid == "detectable_format:json_format":
        s = v.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON") \
            .removeprefix("```").removesuffix("```").strip()
        try:
            json.loads(s)
        except ValueError:
            return False
        return True
    if iid == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", v))
    if iid == "combination:two_responses":
        parts, valid = v.split("******"), []
        for i, r in enumerate(parts):
            if not r.strip():
                if i not in (0, len(parts) - 1):
                    return False
            else:
                valid.append(r)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    if iid == "combination:repeat_prompt":
        return v.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if iid == "startend:end_checker":
        return v.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "startend:quotation":
        s = v.strip()
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    if iid == "change_case:capital_word_frequency":
        n = sum(1 for w in re.findall(r"\b\w+\b", v) if w.isupper())
        return _rel(n, kw["capital_frequency"], kw["capital_relation"])
    if iid == "change_case:english_capital":
        return v.isupper()
    if iid == "change_case:english_lowercase":
        return v.islower()
    if iid == "punctuation:no_comma":
        return "," not in v
    raise ValueError(f"unsupported instruction {iid}")


def _loose_variants(v):
    lines = v.split("\n")
    rm_first = "\n".join(lines[1:]).strip()
    rm_last = "\n".join(lines[:-1]).strip()
    rm_both = "\n".join(lines[1:-1]).strip()
    out = []
    for s in (v, rm_first, rm_last, rm_both):
        out += [s, s.replace("*", "")]
    return [s for s in out if s.strip()]


def score_ifeval(problem, gold, response):
    body = ex.strip_thinking(response or "")
    out = {"score": 0.0, "lenient_score": 0.0, "parse_status": ex.OK, "instructions": [],
           "approx": any(i in APPROX for i in gold["instruction_id_list"])}
    if not body.strip():
        out["parse_status"] = ex.NO_ANSWER
        return out
    strict, loose = [], []
    for iid, kw in zip(gold["instruction_id_list"], gold["kwargs"]):
        s = bool(body.strip()) and check(iid, kw, body)
        lo = any(check(iid, kw, x) for x in _loose_variants(body))
        strict.append(s)
        loose.append(lo)
        out["instructions"].append({"id": iid, "strict": s, "loose": lo})
    out.update(score=float(all(strict)), lenient_score=float(all(loose)))
    return out
