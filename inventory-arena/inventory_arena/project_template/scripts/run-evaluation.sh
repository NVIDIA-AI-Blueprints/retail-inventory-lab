#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Arena runs this script from the project root with an absolute request JSON
# path and an absolute local output directory. The default runs locally.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 REQUEST_JSON OUTPUT_DIRECTORY" >&2
    exit 2
fi

request_path=$1
output_directory=$2

# Customize this entry point for SSH, file copies, or sbatch --wait. A remote
# runner must wait for completion and copy results back before returning zero.
# It also owns remote job cleanup when cancelled. Leave the output directory
# absent until the native evaluator creates it; stage inputs somewhere else.
exec uv run python - "$request_path" "$output_directory" <<'PY'
"""Run the native evaluation command supplied in Arena's JSON request."""

import json
import os
import sys
from pathlib import Path


def main() -> None:
    """Replace this process with the evaluator and preserve its exit status."""
    request_path = Path(sys.argv[1])
    output_directory = Path(sys.argv[2])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if Path(request["result_path"]).resolve().parent != output_directory:
        raise SystemExit("Request result path does not match the output directory")

    # The native CLI waits for every rollout and writes evaluation.json before
    # exiting. Arena then checks the receipt and associates it with this request.
    command = request["argv"]
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
PY
