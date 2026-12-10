from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_full_selection import contract_issues, license_marker, nested_notice_urls


class SelectionReviewTests(unittest.TestCase):
    def test_nested_notices_follow_source_ancestors(self):
        base = "https://github.com/org/repo/blob/" + "a" * 40 + "/"
        row = {"repo": "org/repo", "commit": "a" * 40, "source_path": "vendor/lib/f.py",
               "root_license_urls": [base + "LICENSE"]}
        tree = [{"type": "blob", "mode": "100644", "path": path} for path in (
            "vendor/COPYING", "vendor/lib/LICENSES/MIT.txt", "unrelated/LICENSE", "vendor/lib/licenses.py",
        )]
        tree.append({"type": "blob", "mode": "100755", "path": "LICENSE"})
        self.assertEqual(nested_notice_urls(row, tree), [
            (base + "vendor/COPYING", "100644"),
            (base + "vendor/lib/LICENSES/MIT.txt", "100644"),
        ])

    def test_explicit_gpl_conflict_and_mit_header(self):
        self.assertIsNone(license_marker(b"# SPDX-License-Identifier: MIT\n"))
        self.assertEqual(license_marker(b"# SPDX-License-Identifier: GPL-2.0-only\n"),
                         (1, "GPL-2.0-only", True))
        self.assertFalse(license_marker(b"# Consult the Apache License for external components")[2])
        self.assertEqual(license_marker(b"# This software is distributable under the terms of the GNU\n"
                                        b"# General Public License (GPL) v2, the text follows.\n"),
                         (2, "Pinned file header explicitly declares GPL v2", True))

    def test_source_line_and_relative_import_are_flagged(self):
        row = {"name": "f", "description": "Returns the absolute value represented by an integer input "
               "after applying a fixed offset to the entire numerical result.",
               "source_url": "https://github.com/example/repo/blob/commit/lib.py#L1-L3",
               "prompt": "Implement Python.\n\ndef f(x):\n\nProduce the result."}
        source = b"def f(x):\n    from .utils import helper\n    return helper(x)\n"
        self.assertIn("Function uses a relative import", contract_issues(row, source))
        self.assertIn("Source line range does not resolve", contract_issues(row, b""))
