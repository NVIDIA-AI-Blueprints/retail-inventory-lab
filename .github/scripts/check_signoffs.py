# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Require author DCO sign-offs on PR commits, except Dependabot's own commits."""

from __future__ import annotations

import argparse
import subprocess


def main() -> int:
    """Check the explicit PR range, excluding GitHub's synthetic merge commit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="PR base commit or local base ref")
    parser.add_argument("head", help="PR head commit or local head ref")
    parser.add_argument("--pr-author", help="GitHub login of the PR author, supplied by the workflow")
    args = parser.parse_args()

    # Resolve refs first so invalid or missing history fails instead of passing silently.
    commits = []
    for ref in (args.base, args.head):
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
            check=True,
            capture_output=True,
            text=True,
        )
        commits.append(result.stdout.strip())
    result = subprocess.run(
        ["git", "rev-list", "--reverse", f"{commits[0]}..{commits[1]}"],
        check=True,
        capture_output=True,
        text=True,
    )
    revisions = result.stdout.splitlines()
    failures = 0
    for revision in revisions:
        result = subprocess.run(
            ["git", "show", "--no-patch", "--format=%an%x00%ae%x00%(trailers:key=Signed-off-by,valueonly)", revision],
            check=True,
            capture_output=True,
            text=True,
        )
        name, email, trailers = result.stdout.split("\0", 2)
        author = f"{name} <{email}>"
        # Commit metadata alone is forgeable, so the bot exemption also requires GitHub's PR author.
        if args.pr_author == "dependabot[bot]" and author == (
            "dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>"
        ):
            continue
        if author.casefold() not in {line.strip().casefold() for line in trailers.splitlines()}:
            print(f"{revision[:12]}: missing Signed-off-by: {author}")
            failures += 1
    if failures:
        print(
            "\nTo repair a PR containing only your commits, check out your PR branch locally\n"
            "with a clean working tree and Git user.name/user.email matching the commit author.\n"
            "If you can certify these contributions under the DCO, run:\n\n"
            "  git fetch origin main\n"
            "  git rebase --signoff origin/main\n"
            "  git push --force-with-lease\n\n"
            "This rewrites commit hashes. For mixed-author PRs, each contributor should\n"
            "sign off their own commits; do not use this bulk command on their behalf.\n"
            "For future commits, use git commit -s. See CONTRIBUTING.md."
        )
        return 1
    print(f"DCO requirements verified in {len(revisions)} PR commits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
