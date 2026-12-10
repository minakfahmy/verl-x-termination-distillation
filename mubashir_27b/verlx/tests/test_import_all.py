"""Portfolio export check: every exported module and tool imports (added for the export; see PROVENANCE.md).

Modules that need torch / transformers / peft are skipped with the import error when those are missing; any other
import error (for example a module that is not part of the export) fails.
"""
import importlib
import importlib.util
import pkgutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPTIONAL = ("torch", "transformers", "peft", "safetensors", "bitsandbytes", "accelerate")


def _modules():
    import verlx_harness
    yield "verlx_harness"
    for m in pkgutil.walk_packages(verlx_harness.__path__, "verlx_harness."):
        yield m.name


class ImportAll(unittest.TestCase):
    def _check(self, label, fn):
        try:
            fn()
        except ModuleNotFoundError as e:
            if e.name and e.name.split(".")[0] in OPTIONAL:
                self.skipTest(f"{label}: optional dependency {e.name} missing")
            raise

    def test_every_package_module_imports(self):
        for name in _modules():
            with self.subTest(module=name):
                self._check(name, lambda: importlib.import_module(name))

    def test_every_tool_imports(self):
        tools = sorted((ROOT / "tools").glob("*.py"))
        self.assertTrue(tools)
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            for p in tools:
                with self.subTest(tool=p.name):
                    spec = importlib.util.spec_from_file_location(f"_export_tool_{p.stem}", p)
                    mod = importlib.util.module_from_spec(spec)
                    self._check(p.name, lambda: spec.loader.exec_module(mod))
        finally:
            sys.path.remove(str(ROOT / "tools"))

    def test_slurm_pin_checker_imports(self):
        spec = importlib.util.spec_from_file_location("_export_kd_pins", ROOT / "slurm" / "kd_pins.py")
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


if __name__ == "__main__":
    unittest.main()
