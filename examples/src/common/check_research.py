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
        """Check lineage, official metrics, and both current and historical assets."""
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
            for key in (
                "src_dir_path",
                "run_dir_path",
                "plan_md_path",
                "report_md_path",
            ):
                self.assertFalse(Path(record[key]).is_absolute())
                self.assertTrue((ROOT / record[key]).exists())
            assets = ROOT / record["src_dir_path"] / "assets"
            bundle = ROOT / record["run_dir_path"] / "policy-bundle"
            receipts = list((bundle / "eval").glob("*/evaluation.json"))
            self.assertEqual(len(receipts), 1, slug)
            receipt = json.loads(receipts[0].read_text())
            self.assertEqual(receipt["status"], "complete")
            self.assertEqual(receipt["request_id"], receipts[0].parent.name)

            # Historical reports retain their original measurements. The
            # leaderboard uses the later official receipt for the same KPIs.
            metric_names = json.loads((assets / "historical-metrics.json").read_text())
            self.assertEqual(
                record["metrics"],
                {name: receipt["metrics"][name] for name in metric_names},
            )
            for name, digest in receipt["input_hashes"].items():
                if name.startswith(f"{record['run_dir_path']}/policy-bundle/"):
                    self.assertEqual(
                        hashlib.sha256((ROOT / name).read_bytes()).hexdigest(),
                        digest,
                        name,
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
