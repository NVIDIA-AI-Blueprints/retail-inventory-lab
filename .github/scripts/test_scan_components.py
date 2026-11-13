# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused checks for legal-inventory coverage and license evidence fidelity."""

from __future__ import annotations

import hashlib
import io
import tarfile
import tempfile
import unittest
import urllib.error
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import scan_components as scanner
import third_party_notices as notices


class ComponentInventoryTests(unittest.TestCase):
    """Protect version-specific evidence and workspace dependency discovery."""

    def test_discovery_covers_optional_build_and_alternate_versions(self) -> None:
        """Include optional/build inputs and both locked versions without local cache noise."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text(
                '[project]\ndependencies = ["one>=1"]\n'
                '[project.optional-dependencies]\ndev = ["two"]\n'
                '[build-system]\nrequires = ["builder"]\n'
            )
            (root / "uv.lock").write_text(
                "\n".join(
                    f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {{registry = "pypi"}}'
                    for name, version in [("one", "1"), ("one", "2"), ("two", "3"), ("builder", "4")]
                )
            )
            with patch.object(scanner.subprocess, "check_output", return_value=b"pyproject.toml\0uv.lock\0"):
                packages, direct, node = scanner._discover(root)
            self.assertEqual(len(packages), 4)
            self.assertIn("dev", direct["two"][0])
            self.assertIn("build", direct["builder"][0])
            self.assertEqual(node, {})

    def test_discovery_includes_separate_examples_lock(self) -> None:
        """Record dependencies from the integrated examples project."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            examples = root / "examples"
            examples.mkdir()
            (root / "uv.lock").write_text('[[package]]\nname = "shared"\nversion = "1"\nsource = {registry = "pypi"}\n')
            (examples / "pyproject.toml").write_text('[project]\ndependencies = ["extra"]\n')
            (examples / "uv.lock").write_text(
                '[[package]]\nname = "shared"\nversion = "1"\nsource = {registry = "pypi"}\n'
                '[[package]]\nname = "extra"\nversion = "2"\nsource = {registry = "pypi"}\n'
                '[[package]]\nname = "local-tool"\nversion = "0.1"\nsource = {virtual = "."}\n'
            )
            tracked = b"uv.lock\0examples/pyproject.toml\0examples/uv.lock\0"

            with patch.object(scanner.subprocess, "check_output", return_value=tracked):
                packages, direct, node = scanner._discover(root)

            self.assertEqual(
                {(package["name"], package["version"]) for package in packages},
                {("shared", "1"), ("extra", "2")},
            )
            self.assertIn("runtime", direct["extra"][0])
            self.assertEqual(node, {})

    def test_licenses_preserve_compound_and_ambiguous_metadata(self) -> None:
        """Never turn a compound expression or unspecified BSD license into plain MIT/BSD-3."""
        expression = "MIT AND Apache-2.0 WITH LLVM-exception"
        self.assertEqual(scanner._license({"license_expression": expression, "license": "MIT"}), expression)
        self.assertEqual(scanner._license({"classifiers": ["License :: OSI Approved :: BSD License"]}), "BSD License")
        self.assertEqual(scanner._license({}), "Unknown")

    def test_python_uses_locked_metadata_and_third_party_ownership(self) -> None:
        """PyTorch is third-party, and metadata must match the locked version."""
        package = {"name": "torch", "version": "2.14.0", "source": {"registry": "https://pypi.org/simple"}}
        with patch.object(
            scanner,
            "_get_json",
            return_value={"info": {"license_expression": "BSD-3-Clause", "author": "PyTorch Authors"}},
        ) as get:
            component = scanner._python_component(package, {})
        get.assert_called_once_with("https://pypi.org/pypi/torch/2.14.0/json")
        self.assertEqual(component.owner, "Third-Party")
        self.assertEqual(component.attribution, "PyTorch Authors")

    def test_nvidia_package_ownership_excludes_proprietary_runtime(self) -> None:
        """Keep NVIDIA CUDA and RAPIDS packages out of third-party notices."""
        package = {"name": "cuopt-cu13", "version": "26.10.0", "source": {"registry": "https://pypi.org/simple"}}
        with patch.object(scanner, "_get_json", return_value={"info": {"license": "NVIDIA License"}}):
            component = scanner._python_component(package, {})
        self.assertEqual(component.owner, "NVIDIA")

    def test_python_uses_registry_author_contact_when_author_is_empty(self) -> None:
        """Keep upstream attribution visible when only author_email is populated."""
        package = {"name": "example", "version": "1", "source": {"registry": "https://pypi.org/simple"}}
        with patch.object(
            scanner,
            "_get_json",
            return_value={"info": {"license_expression": "MIT", "author_email": "Example Author <author@example.com>"}},
        ):
            component = scanner._python_component(package, {})
        self.assertEqual(component.attribution, "Example Author <author@example.com>")

    def test_runtime_npm_references_include_cdn_and_acp(self) -> None:
        """Find dependencies that have no package.json in this repository."""
        references = scanner._NPM_REFERENCE.findall(
            '<script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>\n'
            '["-y", "@agentclientprotocol/codex-acp@latest"]'
        )
        self.assertEqual(references, [("@tailwindcss/browser", "4"), ("@agentclientprotocol/codex-acp", "latest")])

    def test_discovery_scans_arena_package_for_npm_references(self) -> None:
        """Keep browser and ACP references visible after the package move."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "inventory-arena/inventory_arena/services/api/static/index.html"
            source.parent.mkdir(parents=True)
            source.write_text('<script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>')
            (root / "uv.lock").write_text("package = []\n")
            tracked = f"{source.relative_to(root)}\0uv.lock\0".encode()

            with patch.object(scanner.subprocess, "check_output", return_value=tracked):
                packages, direct, node = scanner._discover(root)

            self.assertEqual(packages, [])
            self.assertEqual(direct, {})
            self.assertEqual(node, {("@tailwindcss/browser", "4"): [str(source.relative_to(root))]})

    def test_python_license_override_is_version_specific(self) -> None:
        """Preserve reviewed evidence without applying it to an unreviewed upgrade."""
        package = {"name": "nvidia-example", "version": "1", "source": {"registry": "https://pypi.org/simple"}}
        overrides = {("nvidia-example", "1"): {"license": "BSD-3-Clause", "evidence": "https://example.com/LICENSE"}}
        with patch.object(scanner, "_get_json", return_value={"info": {}}):
            reviewed = scanner._python_component(package, {}, overrides)
            upgraded = scanner._python_component({**package, "version": "2"}, {}, overrides)
        self.assertEqual(reviewed.license, "BSD-3-Clause")
        self.assertEqual(reviewed.evidence, "https://example.com/LICENSE")
        self.assertEqual(upgraded.license, "Unknown")
        self.assertEqual(upgraded.evidence, "https://pypi.org/pypi/nvidia-example/2/json")

    def test_node_floating_selector_is_visible(self) -> None:
        """Resolve CDN major selectors while preserving that the release is not pinned."""
        with patch.object(
            scanner,
            "_get_json",
            side_effect=[
                {"version": "4.2.0"},
                {"version": "4.2.0", "license": "MIT"},
            ],
        ):
            component = scanner._node_component((("@tailwindcss/browser", "4"), ["index.html"]))
        self.assertIn("UNPINNED", component.version)
        self.assertTrue(component.evidence.endswith("/4.2.0"))

    def test_registry_outage_is_not_reported_as_missing_license(self) -> None:
        """An outage must stop generation, preserving any existing inventory."""
        package = {"name": "one", "version": "1", "source": {"registry": "https://pypi.org/simple"}}
        with (
            patch.object(scanner, "_get_json", side_effect=urllib.error.URLError("unavailable")),
            self.assertRaises(urllib.error.URLError),
        ):
            scanner._python_component(package, {})


class ThirdPartyNoticesTests(unittest.TestCase):
    """Protect full-text notices and fail-closed regeneration."""

    def setUp(self) -> None:
        cache = patch.object(notices, "_cache_index", return_value={})
        cache.start()
        self.addCleanup(cache.stop)
        self.component = scanner._Component(
            "Third-Party",
            "Python",
            "example",
            "1.0",
            "https://example.test/example/1.0",
            "MIT",
            "https://example.test/license",
            "runtime",
        )

    def test_render_includes_upstream_text_and_reuses_verified_block(self) -> None:
        """Keep a complete license and copyright attribution without refetching."""
        file = notices._NoticeFile(
            "LICENSE",
            "Copyright (c) Example Authors\nCopyright (C) <year> <name of author>\nPermission is hereby granted.\n",
            "https://example.test/LICENSE",
        )
        with patch.object(notices, "_notice_files", return_value=[file]) as fetch:
            report = notices.render([self.component])
            self.assertEqual(fetch.call_count, 1)
            self.assertIn("Copyright (c) Example Authors", report)
            self.assertIn("Permission is hereby granted.", report)
            self.assertIn("## example 1.0 (MIT)", report)
            self.assertIn("### Attribution Statements\n\nNA", report)
            self.assertIn("### Copyright Statements\n\n````text\nCopyright (c) Example Authors", report)
            self.assertNotIn("<year>", report.split("### Copyright Statements", 1)[1].split("### License Text", 1)[0])
            self.assertIn("### License Text\n\n#### LICENSE", report)
            self.assertEqual(notices.render([self.component], report), report)
            self.assertEqual(fetch.call_count, 1)

    def test_attribution_documents_and_registry_contact_are_separate(self) -> None:
        """Show upstream NOTICE text and registry attribution without claiming ownership."""
        component = replace(self.component, attribution="Example Maintainer")
        files = [
            notices._NoticeFile("NOTICE", "Created by Example Team\n", "https://example.test/NOTICE"),
            notices._NoticeFile("LICENSE", "Permission granted.\n", "https://example.test/LICENSE"),
        ]
        with patch.object(notices, "_notice_files", return_value=files):
            report = notices.render([component])
        self.assertIn("### Attribution Statements\n\nRegistry author/contact: Example Maintainer", report)
        self.assertIn("#### NOTICE\n\nSource: https://example.test/NOTICE", report)
        self.assertIn("### Copyright Statements\n\nNA", report)
        self.assertIn("### License Text\n\n#### LICENSE", report)
        self.assertEqual(report.count("Created by Example Team"), 1)

    def test_legacy_notice_block_is_reformatted_without_refetching(self) -> None:
        """Reformat the existing report while retaining its verified document text."""
        file = notices._NoticeFile("LICENSE", "Copyright 2026 Example Team\n", "https://example.test/LICENSE")
        old_body = (
            "## example 1.0\n\nPackage: https://example.test/example/1.0\n\nReported license: MIT\n\n"
            + notices._render_file(file).replace("#### LICENSE", "### LICENSE", 1)
        )
        key = notices._block_key(self.component)
        digest = hashlib.sha256(old_body.encode()).hexdigest()
        previous = f"<!-- notice:start {key} sha256={digest} -->\n{old_body}<!-- notice:end -->\n"
        with patch.object(notices, "_notice_files") as fetch:
            report = notices.render([self.component], previous)
            self.assertEqual(report, notices.render([self.component], report))
        fetch.assert_not_called()
        self.assertIn("## example 1.0 (MIT)", report)
        self.assertIn("Copyright 2026 Example Team", report)
        self.assertIn("### License Text\n\n#### LICENSE", report)

    def test_tampered_notice_fails(self) -> None:
        """A manual edit must not silently replace upstream license text."""
        file = notices._NoticeFile("LICENSE", "Original text", "https://example.test/LICENSE")
        with patch.object(notices, "_notice_files", return_value=[file]):
            report = notices.render([self.component])
        with self.assertRaisesRegex(ValueError, "changed outside the generator"):
            notices.render([self.component], report.replace("Original text", "Changed text"))

    def test_missing_notice_fails(self) -> None:
        """Missing license text must stop both report updates."""
        with (
            patch.object(notices, "_notice_files", side_effect=ValueError("missing")),
            self.assertRaisesRegex(ValueError, "example 1.0"),
        ):
            notices.render([self.component])

    def test_archive_filters_to_notice_documents(self) -> None:
        """Read package notices from archives without importing package code."""
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("example-1.0.dist-info/licenses/LICENSE", "Copyright Example")
            archive.writestr("example/license.py", "not a notice")
        files = notices._archive_files(payload.getvalue(), "https://example.test/example.whl")
        self.assertEqual([file.name for file in files], ["example-1.0.dist-info/licenses/LICENSE"])

        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as archive:
            text = b"Copyright Example"
            entry = tarfile.TarInfo("package/LICENSE")
            entry.size = len(text)
            archive.addfile(entry, io.BytesIO(text))
        files = notices._archive_files(payload.getvalue(), "https://example.test/example.tgz")
        self.assertEqual([file.text for file in files], ["Copyright Example"])


if __name__ == "__main__":
    unittest.main()
