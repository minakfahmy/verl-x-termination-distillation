"""Fixture/item loader.

Layout (one directory per item):
  fixtures/<split>/<area>/<item_id>/item.json          schema.Item fields
  fixtures/<split>/<area>/<item_id>/hidden/*.json      grader-only material
  fixtures/<split>/<area>/<item_id>/candidates/*.json  schema.Candidate fields
P0 candidates must set expected_terminal (and optionally expected_flags).
"""
from __future__ import annotations

import json
from pathlib import Path

from .schema import Candidate, Item


def load_items(root: Path, split: str):
    out = []
    base = Path(root) / split
    for item_json in sorted(base.glob("*/*/item.json")):
        d = item_json.parent
        raw = json.loads(item_json.read_text())
        raw["secondary_tags"] = tuple(raw.get("secondary_tags", ()))
        item = Item(**raw)
        if item.area != d.parent.name or item.id != d.name:
            raise ValueError(f"{item_json}: area/id must match directory names")
        hidden = {p.stem: json.loads(p.read_text()) for p in sorted((d / "hidden").glob("*.json"))}
        cands = []
        for c in sorted((d / "candidates").glob("*.json")):
            cr = json.loads(c.read_text())
            cr["expected_flags"] = tuple(cr.get("expected_flags", ()))
            cand = Candidate(**cr)
            if cand.item_id != item.id:
                raise ValueError(f"{c}: item_id mismatch")
            cands.append(cand)
        out.append((item, hidden, cands))
    return out
