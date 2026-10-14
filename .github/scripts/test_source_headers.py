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
from check_source_headers import _has_header, _header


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

    def test_headers(self) -> None:
        """Validate SPDX notices for every supported source language."""
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".py", ".sh", ".js", ".cjs", ".html"):
                header = _header(suffix)
                cases = {
                    "valid": (header + "\n", True),
                    "empty": ("", False),
                    "missing": ("some source\n", False),
                    "partial": (header.splitlines()[0] + "\n", False),
                    "wrong-license": (header.replace("Apache-2.0", "MIT"), False),
                    "wrong-copyright": (header.replace("NVIDIA CORPORATION", "Someone Else"), False),
                    "misplaced": ("some source\n" + header, False),
                }
                if suffix in {".py", ".sh"}:
                    cases["shebang"] = ("#!/usr/bin/env python3\n" + header, True)
                for name, (source, expected) in cases.items():
                    with self.subTest(suffix=suffix, case=name):
                        path = Path(directory) / f"source{suffix}"
                        path.write_text(source, encoding="utf-8")
                        self.assertEqual(_has_header(path), expected)


if __name__ == "__main__":
    unittest.main()
