# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Starting point for a project-specific evaluator, with no simulator dependency.

Read the request with evaluation_contract.load_request, verify its input files
with verify_inputs, execute your evaluator, and publish numeric metrics plus
artifact paths with publish_result. The helper verifies inputs again before
publishing. Keep simulator semantics in your chosen tool.
"""


def main() -> None:
    """Explain the missing implementation without creating a success receipt."""
    raise SystemExit(
        "Implement evaluation/evaluate_custom.py for this project's evaluator. "
        "See evaluation/evaluation_contract.py for the request and result helpers."
    )


if __name__ == "__main__":
    main()
