"""Enforced environment pins for the KD Slurm jobs (slurm/kd_pins.json + kd_pins.py; review 5ea60e18 M1)."""
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "slurm"))

import kd_pins  # noqa: E402


class Pins(unittest.TestCase):
    def setUp(self):
        self.pins = json.loads((REPO / "slurm" / "kd_pins.json").read_text())

    def test_pinned_set(self):
        self.assertEqual(self.pins["packages"]["transformers"], "5.17.0")
        self.assertEqual(set(self.pins["packages"]), {"torch", "transformers", "peft", "safetensors", "bitsandbytes",
                                                      "accelerate", "flash-linear-attention", "causal-conv1d", "einops"})

    def test_mismatches_named(self):
        ok = dict(self.pins["packages"])
        self.assertEqual(kd_pins.mismatches(self.pins, self.pins["python"], ok.get), [])
        bad = dict(ok, peft="0.22.0")
        bad.pop("einops")
        got = kd_pins.mismatches(self.pins, "3.12.3", bad.get)
        self.assertEqual(got, ["python 3.12.3 != 3.11.12", "einops MISSING != 0.8.1", "peft 0.22.0 != 0.21.0"])

    # test_preflight_enforces_pins: removed in the portfolio export (needs material not exported; see PROVENANCE.md)


if __name__ == "__main__":
    unittest.main()
