# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check NVIDIA license headers in Git-tracked source files."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_COMMENT_PREFIXES = {".py": "#", ".sh": "#", ".js": "//", ".cjs": "//", ".mjs": "//", ".html": ""}
_PRESERVED_ASSET_DIRS = (Path("examples/.agents"), Path("examples/runs"))
_LICENSE_PATTERN = (
    r"SPDX-FileCopyrightText: Copyright \(c\) (?P<start>[1-9][0-9]{3})(?:-(?P<end>[1-9][0-9]{3}))?, "
    r"NVIDIA CORPORATION & AFFILIATES\. All rights reserved\."
    "\n"
    r"SPDX-License-Identifier: Apache-2\.0"
)


def _header_pattern(suffix: str) -> str:
    """Wrap the license regex in the source language's comment syntax."""
    prefix = re.escape(_COMMENT_PREFIXES[suffix])
    if suffix == ".html":
        return f"<!--\n{_LICENSE_PATTERN}\n-->\n"
    return "\n".join(f"{prefix} {line}" for line in _LICENSE_PATTERN.splitlines()) + "\n"


def _has_header(path: Path) -> bool:
    """Require both SPDX lines at the top, after an optional shebang."""
    source = path.read_text(encoding="utf-8")
    if source.startswith("#!"):
        source = source.partition("\n")[2]
    match = re.match(_header_pattern(path.suffix), source)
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
    # Imported skill assets and frozen run evidence retain their original bytes.
    sources = [
        path
        for path in paths
        if path.suffix in _COMMENT_PREFIXES
        and not any(path.is_relative_to(directory) for directory in _PRESERVED_ASSET_DIRS)
    ]
    missing = [path for path in sources if not _has_header(_ROOT / path)]
    for path in missing:
        print(f"Missing or incorrect NVIDIA source header: {path}")
    if missing:
        return 1
    print(f"NVIDIA source headers verified in {len(sources)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
