# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check NVIDIA license headers in Git-tracked source files."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_COMMENT_PREFIXES = {".py": "#", ".sh": "#", ".js": "//", ".cjs": "//", ".html": ""}
_LICENSE_TEXT = """\
SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0"""


def _header(suffix: str) -> str:
    """Format the required text using the source language's comments."""
    prefix = _COMMENT_PREFIXES[suffix]
    if suffix == ".html":
        return f"<!--\n{_LICENSE_TEXT}\n-->\n"
    return "\n".join(f"{prefix} {line}" if line else prefix for line in _LICENSE_TEXT.splitlines()) + "\n"


def _has_header(path: Path) -> bool:
    """Require both SPDX lines at the top, after an optional shebang."""
    source = path.read_text(encoding="utf-8")
    if source.startswith("#!"):
        source = source.partition("\n")[2]
    # Keep the notice exact while allowing creation and last-modification years.
    pattern = re.escape(_header(path.suffix)).replace(
        "2026\\-2026", r"(?P<start>[1-9][0-9]{3})(?:-(?P<end>[1-9][0-9]{3}))?"
    )
    match = re.match(pattern, source)
    if match is None:
        return False
    start = int(match["start"])
    end = int(match["end"]) if match["end"] is not None else start
    return start <= end


def main() -> int:
    """Report every tracked source file missing the required header."""
    # Git defines the scope so local notes and generated files are not scanned.
    result = subprocess.run(["git", "ls-files", "-z"], cwd=_ROOT, check=True, capture_output=True)
    paths = [Path(name.decode()) for name in result.stdout.split(b"\0") if name]
    sources = [path for path in paths if path.suffix in _COMMENT_PREFIXES]
    missing = [path for path in sources if not _has_header(_ROOT / path)]
    for path in missing:
        print(f"Missing or incorrect NVIDIA source header: {path}")
    if missing:
        return 1
    print(f"NVIDIA source headers verified in {len(sources)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
