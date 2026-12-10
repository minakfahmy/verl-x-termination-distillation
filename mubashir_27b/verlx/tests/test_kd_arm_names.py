"""Canonical arm naming (verlx_harness/kd/arm_names.py): A2 = S, A3 = D1, A4 = D2; T0 / T0-F baselines.

Dependency-free: the mapping test and a grep-based consistency check over the KD docs and code. Every study label
A2 / A3 / A4 in a canonical KD file must sit inside an explicit, CORRECT pairing with its internal id
("A4 (D2)", "D2 (A4)", "A4 = D2", "D2=A4", "| A4 | D2 |") or inside an ordered list "A2 / A3 / A4"; any wrong pairing
fails, and the superseded A0 / A1 labels may not appear at all. docs/SDGEN_SCOPE_OPTIONS.md (the superseded
self-distillation design) is exempt from the rule but must carry the SUPERSEDED header with the mapping table.
Verbatim review copies (docs/KD_REVIEW_*.md) are exempt (they are quoted, never edited)."""
import re
import unittest
from pathlib import Path

from verlx_harness.kd import arm_names as AN

REPO = Path(__file__).resolve().parents[1]
LABEL = r"A[2-4]"
ID = r"(?:T0-F|T0|D1|D2|S)"
PAIR_FORMS = [                                      # (regex, label group, id group)
    (rf"\b({LABEL})\s*\(\s*({ID})\s*\)", 1, 2),
    (rf"\b({ID})\s*\(\s*({LABEL})\s*\)", 2, 1),
    (rf"\b({LABEL})\s*=\s*({ID})(?![\w-])", 1, 2),
    (rf"(?<![\w-])({ID})\s*=\s*({LABEL})\b", 2, 1),
    (rf"\|\s*({LABEL})\s*\|\s*({ID})\s*\|", 1, 2),
]
TRIPLE = r"\bA2\s*[/|,]\s*A3\s*[/|,]\s*A4\b"
ID_TRIPLE_ANY = r"\b(S|D1|D2)\s*/\s*(S|D1|D2)\s*/\s*(S|D1|D2)\s*\(\s*(A[2-4])\s*/\s*(A[2-4])\s*/\s*(A[2-4])\s*\)"


def canonical_files():
    fs = [p for p in sorted((REPO / "docs").glob("KD_*.md")) if not p.name.startswith("KD_REVIEW_")]
    fs += [p for p in sorted((REPO / "verlx_harness" / "kd").glob("*.py")) if p.name != "arm_names.py"]
    fs += sorted((REPO / "tools").glob("kd_*.py")) + sorted((REPO / "slurm").glob("kd_*"))
    return fs


def violations(text: str, name: str = "<text>") -> list:
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        where = f"{name}:{n}"
        if re.search(r"\bA[01]\b", line):
            out.append(f"{where}: superseded label A0/A1 in a canonical file: {line.strip()[:100]}")
        covered = []
        for rx, gl, gi in PAIR_FORMS:
            for m in re.finditer(rx, line):
                if AN.ALIASES.get(m.group(gl)) != m.group(gi):
                    out.append(f"{where}: wrong pairing {m.group(0)!r} (canonical {AN.label(m.group(gl))})")
                covered.append(m.span())
        for m in re.finditer(TRIPLE, line):
            covered.append(m.span())
        for m in re.finditer(ID_TRIPLE_ANY, line):
            ids, labs = m.group(1, 2, 3), m.group(4, 5, 6)
            if [AN.ALIASES[x] for x in labs] != list(ids):
                out.append(f"{where}: wrong grouped pairing {m.group(0)!r}")
        for m in re.finditer(rf"\b{LABEL}\b", line):
            if not any(a <= m.start() and m.end() <= b for a, b in covered):
                out.append(f"{where}: unpaired study label {m.group(0)!r}: {line.strip()[:100]}")
    return out


class Mapping(unittest.TestCase):
    def test_canonical_mapping(self):
        self.assertEqual(AN.ALIASES, {"A2": "S", "A3": "D1", "A4": "D2"})
        self.assertEqual(AN.INTERNAL, {"S": "A2", "D1": "A3", "D2": "A4"})
        self.assertEqual(AN.BASELINES, ("T0", "T0-F"))
        for lab, iid in AN.ALIASES.items():
            self.assertEqual(AN.internal(lab), iid)
            self.assertEqual(AN.internal(iid), iid)
            self.assertEqual(AN.study(iid), lab)
            self.assertEqual(AN.label(lab), f"{lab} ({iid})")
        self.assertEqual(AN.label("T0-F"), "T0-F")
        for bad in ("A0", "A1", "A5", "D3", "s"):
            with self.assertRaises(ValueError):
                AN.internal(bad)

    def test_internal_ids_unchanged_in_the_trainer(self):
        src = (REPO / "verlx_harness" / "kd" / "trainer.py").read_text()
        self.assertIn('ARMS = ("S", "D1", "D2")', src)      # data / attestations depend on these ids
        self.assertEqual(tuple(AN.INTERNAL), ("S", "D1", "D2"))

    # test_prereg_table_matches: removed in the portfolio export (needs material not exported; see PROVENANCE.md)

    # test_sdgen_scope_marked_superseded: removed in the portfolio export (needs material not exported; see PROVENANCE.md)


class DocsAndCodeConsistency(unittest.TestCase):
    def test_rule_catches_errors(self):
        self.assertEqual(violations("A4 (D2) vs A3 (D1); S = A2; | A2 | S |; S / D1 / D2 (A2 / A3 / A4)"), [])
        for bad in ("A2 (D1)", "D2 = A3", "| A3 | S |", "the A4 arm", "A0 base", "S / D1 / D2 (A3 / A2 / A4)"):
            self.assertTrue(violations(bad), bad)
        self.assertEqual(violations("one A30 per job"), [])

    def test_canonical_files_use_labels_consistently(self):
        bad = []
        for p in canonical_files():
            bad += violations(p.read_text(), str(p.relative_to(REPO)))
        self.assertEqual(bad, [], "\n".join(bad))


if __name__ == "__main__":
    unittest.main()
