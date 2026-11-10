# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate checked-in experiment lineage, artifact hashes, and portable report links."""

import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLUGS = (
    "baseline-ss-policy",
    "tuned-ss-thresholds",
    "cuopt-multiechelon-optimization",
    "ppo-graph-cuopt-refinement",
)


class ResearchArtifactChecks(unittest.TestCase):
    """Keep the curated UI entries and selected inputs usable in a clean checkout."""

    def test_records_and_evidence(self):
        """Each of four historical records has complete local evidence and an intact parent chain."""
        records = [
            json.loads(p.read_text())
            for p in (ROOT / ".arena/experiments").glob("*.json")
        ]
        self.assertEqual(len(records), 4)
        by_slug = {Path(d["src_dir_path"]).name: d for d in records}
        parent = None
        for slug in SLUGS:
            record = by_slug[slug]
            self.assertEqual(record["parent_id"], parent)
            parent = record["id"]
            for key in ("src_dir_path", "plan_md_path", "report_md_path"):
                self.assertFalse(Path(record[key]).is_absolute())
                self.assertTrue((ROOT / record[key]).exists())
            assets = ROOT / record["src_dir_path"] / "assets"
            self.assertEqual(
                record["metrics"],
                json.loads((assets / "historical-metrics.json").read_text()),
            )
            for name, digest in json.loads(
                (assets / "sha256.json").read_text()
            ).items():
                self.assertEqual(
                    hashlib.sha256((assets / name).read_bytes()).hexdigest(),
                    digest,
                    name,
                )

    def test_report_sections_and_links(self):
        """All workflow reports follow the requested template and local links resolve."""
        sections = [
            "Abstract",
            "Method",
            "Results (KPIs)",
            "Learnings",
            "Conclusions",
            "References",
        ]
        reports = list((ROOT / "src").glob("*/README.md"))
        for p in reports:
            text = p.read_text()
            self.assertEqual(re.findall(r"^## (.+)$", text, re.M), sections, str(p))
        for p in [ROOT / "README.md", *reports, *list((ROOT / "plans").glob("*.md"))]:
            for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", p.read_text()):
                if "://" in target or target.startswith("#"):
                    continue
                self.assertTrue(
                    (p.parent / target.split("#")[0]).exists(), f"{p}: {target}"
                )


if __name__ == "__main__":
    unittest.main()
