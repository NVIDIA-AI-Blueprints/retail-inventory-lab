#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bundle the existing animation scenes into an offline, single-file slideshow."""

import base64
import json
import mimetypes
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def scene(section: int) -> str:
    folder = HERE.parent / "animation" / f"section{section}"
    html = (folder / "index.html").read_text()
    html = re.sub(
        r'(<img\b[^>]*\bsrc=")([^"]+)(")',
        lambda match: match[1] + data_uri(folder / match[2]) + match[3],
        html,
    )
    code = (folder / "scene.js").read_text()
    html = html.replace('<script src="scene.js"></script>', f"<script>{code}</script>")
    return html


def main() -> None:
    frames = json.dumps([scene(1), scene(2)], ensure_ascii=True).replace("<", r"\u003c")
    html = (HERE / "template.html").read_text()
    html = html.replace("__SCENES_JSON__", frames)
    output = ROOT / "docs/demo-slideshow.html"
    output.write_text(html)
    print(f"Wrote {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
