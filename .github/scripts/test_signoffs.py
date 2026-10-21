# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the DCO check against real temporary Git histories."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_CHECKER = Path(__file__).with_name("check_signoffs.py").resolve()


class SignoffTests(unittest.TestCase):
    """Check trailer identity and PR commit selection without touching the checkout."""

    def test_pr_signoffs(self) -> None:
        """Reject unsigned and mismatched commits, including earlier PR commits."""
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ)
            env.update(
                GIT_AUTHOR_NAME="Example Author",
                GIT_AUTHOR_EMAIL="author@example.com",
                GIT_COMMITTER_NAME="Example Committer",
                GIT_COMMITTER_EMAIL="committer@example.com",
            )

            def git(*args: str) -> str:
                result = subprocess.run(
                    ["git", "-c", "commit.gpgsign=false", *args],
                    cwd=directory,
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return result.stdout.strip()

            git("init", "--quiet")
            git("commit", "--allow-empty", "-m", "Unsigned existing base")
            base = git("rev-parse", "HEAD")
            signoff = "Signed-off-by: Example Author <author@example.com>"
            cases = [
                ("Valid\n\n" + signoff, 0),
                ("Unsigned", 1),
                ("Wrong signer\n\nSigned-off-by: Someone Else <else@example.com>", 1),
                ("Malformed\n\nSigned-off-by: Example Author", 1),
                ("Quoted body\n\n" + signoff + "\n\nMore prose after the quoted line.", 1),
                ("Multiple\n\nSigned-off-by: Other Person <other@example.com>\n" + signoff, 0),
            ]
            for message, expected in cases:
                with self.subTest(message=message):
                    git("checkout", "--detach", base)
                    git("commit", "--allow-empty", "-m", message)
                    # A signed tip must not hide an unsigned earlier commit.
                    git("commit", "--allow-empty", "-m", "Signed tip\n\n" + signoff)
                    head = git("rev-parse", "HEAD")
                    # The checked-out commit is not the PR head in GitHub Actions.
                    git("commit", "--allow-empty", "-m", "Unsigned synthetic checkout")
                    result = subprocess.run(
                        [sys.executable, str(_CHECKER), base, head],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                    if expected:
                        self.assertIn("git fetch origin main", result.stdout)
                        self.assertIn("git rebase --signoff origin/main", result.stdout)
                        self.assertIn("git push --force-with-lease", result.stdout)
                        self.assertIn("For mixed-author PRs", result.stdout)
                    else:
                        self.assertNotIn("git push --force-with-lease", result.stdout)
            result = subprocess.run(
                [sys.executable, str(_CHECKER), "nonexistent-ref", "HEAD"],
                cwd=directory,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_only_dependabot_commits_in_dependabot_prs_are_exempt(self) -> None:
        """A bot PR cannot exempt a human commit or a forged bot author email."""
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ)
            env.update(GIT_COMMITTER_NAME="Example Committer", GIT_COMMITTER_EMAIL="committer@example.com")

            def git(*args: str) -> str:
                result = subprocess.run(
                    ["git", "-c", "commit.gpgsign=false", *args],
                    cwd=directory,
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return result.stdout.strip()

            git("init", "--quiet")
            env.update(GIT_AUTHOR_NAME="Example Author", GIT_AUTHOR_EMAIL="author@example.com")
            git("commit", "--allow-empty", "-m", "Unsigned existing base")
            base = git("rev-parse", "HEAD")
            cases = [
                ("dependabot[bot]", "49699333+dependabot[bot]@users.noreply.github.com", "dependabot[bot]", 0),
                ("dependabot[bot]", "49699333+dependabot[bot]@users.noreply.github.com", "human", 1),
                ("dependabot[bot]", "attacker@example.com", "dependabot[bot]", 1),
                ("Example Author", "author@example.com", "dependabot[bot]", 1),
            ]
            for name, email, pr_author, expected in cases:
                with self.subTest(name=name, email=email, pr_author=pr_author):
                    git("checkout", "--detach", base)
                    env.update(GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email)
                    git("commit", "--allow-empty", "-m", "Unsigned")
                    head = git("rev-parse", "HEAD")
                    result = subprocess.run(
                        [sys.executable, str(_CHECKER), base, head, "--pr-author", pr_author],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
