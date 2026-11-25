# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify source-header enforcement and supported comment syntax."""

from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_source_headers
from check_source_headers import _has_header


def _header(suffix: str) -> str:
    """Build literal test fixtures independently of the checker's regex."""
    text = (
        "SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        "SPDX-License-Identifier: Apache-2.0"
    )
    if suffix == ".html":
        return f"<!--\n{text}\n-->\n"
    prefix = "//" if suffix in {".js", ".cjs", ".mjs"} else "#"
    return "\n".join(f"{prefix} {line}" for line in text.splitlines()) + "\n"


class SourceHeaderTests(unittest.TestCase):
    """Exercise valid headers and missing, misplaced, or altered notices."""

    def test_tracked_files_fail_ci_until_corrected(self) -> None:
        """Fail for tracked source, ignoring untracked files and non-source data."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "--quiet", directory], check=True)
            source = root / "new.py"
            source.write_text("print('hello')\n", encoding="utf-8")
            (root / "notes.md").write_text("Personal notes", encoding="utf-8")
            (root / "untracked.py").write_text("", encoding="utf-8")
            subprocess.run(["git", "add", "new.py", "notes.md"], cwd=root, check=True)
            with patch.object(check_source_headers, "_ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(check_source_headers.main(), 1)
                source.write_text(_header(".py") + "print('hello')\n", encoding="utf-8")
                self.assertEqual(check_source_headers.main(), 0)

    def test_preserved_example_assets_keep_original_bytes(self) -> None:
        """Exclude frozen evidence and imported skills while checking maintained examples."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "--quiet", directory], check=True)
            for relative in (
                "examples/.agents/skills/tool.py",
                "examples/runs/frozen/policy.py",
                "examples/src/policy.py",
            ):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("print('example')\n", encoding="utf-8")
            subprocess.run(["git", "add", "examples"], cwd=root, check=True)
            with patch.object(check_source_headers, "_ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(check_source_headers.main(), 1)
                maintained = root / "examples/src/policy.py"
                maintained.write_text(_header(".py") + maintained.read_text(), encoding="utf-8")
                self.assertEqual(check_source_headers.main(), 0)

    def test_headers(self) -> None:
        """Validate SPDX notices for every supported source language."""
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".py", ".sh", ".js", ".cjs", ".mjs", ".html"):
                header = _header(suffix)
                cases = {
                    "valid": (header + "\n", True),
                    "single-year": (header.replace("2026-2026", "2026"), True),
                    "older-year": (header.replace("2026-2026", "2020"), True),
                    "year-range": (header.replace("2026-2026", "2020-2026"), True),
                    "later-year-range": (header.replace("2026-2026", "2026-2028"), True),
                    "reversed-range": (header.replace("2026-2026", "2026-2020"), False),
                    "short-year": (header.replace("2026-2026", "26"), False),
                    "invalid-year": (header.replace("2026-2026", "0000"), False),
                    "missing-year": (header.replace("2026-2026", ""), False),
                    "open-range": (header.replace("2026-2026", "2026-"), False),
                    "year-list": (header.replace("2026-2026", "2020, 2026"), False),
                    "empty": ("", False),
                    "missing": ("some source\n", False),
                    "partial": (header.splitlines()[0] + "\n", False),
                    "wrong-license": (header.replace("Apache-2.0", "MIT"), False),
                    "wrong-license-punctuation": (header.replace("Apache-2.0", "Apache-2x0"), False),
                    "wrong-copyright-punctuation": (header.replace("AFFILIATES.", "AFFILIATES!"), False),
                    "wrong-copyright": (header.replace("NVIDIA CORPORATION", "Someone Else"), False),
                    "misplaced": ("some source\n" + header, False),
                }
                if suffix in {".py", ".sh", ".mjs"}:
                    shebang = "#!/usr/bin/env node\n" if suffix == ".mjs" else "#!/usr/bin/env python3\n"
                    cases["shebang"] = (shebang + header, True)
                    cases["shebang-single-year"] = (shebang + header.replace("2026-2026", "2026"), True)
                for name, (source, expected) in cases.items():
                    with self.subTest(suffix=suffix, case=name):
                        path = Path(directory) / f"source{suffix}"
                        path.write_text(source, encoding="utf-8")
                        self.assertEqual(_has_header(path), expected)


if __name__ == "__main__":
    unittest.main()
