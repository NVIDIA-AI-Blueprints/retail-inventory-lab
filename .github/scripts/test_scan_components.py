# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused checks for legal-inventory coverage and license evidence fidelity."""

from __future__ import annotations

import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import scan_components as scanner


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
            (root / "uv.lock").write_text(
                '[[package]]\nname = "shared"\nversion = "1"\nsource = {registry = "pypi"}\n'
            )
            (examples / "pyproject.toml").write_text('[project]\ndependencies = ["extra"]\n')
            (examples / "uv.lock").write_text(
                '[[package]]\nname = "shared"\nversion = "1"\nsource = {registry = "pypi"}\n'
                '[[package]]\nname = "extra"\nversion = "2"\nsource = {registry = "pypi"}\n'
                '[[package]]\nname = "local-tool"\nversion = "0.1"\nsource = {virtual = "."}\n'
            )
            tracked = b"uv.lock\0examples/pyproject.toml\0examples/uv.lock\0"

            with patch.object(scanner.subprocess, "check_output", return_value=tracked):
                packages, direct, node = scanner._discover(root)

            self.assertEqual({(package["name"], package["version"]) for package in packages}, {("shared", "1"), ("extra", "2")})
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
        with patch.object(scanner, "_get_json", return_value={"info": {"license_expression": "BSD-3-Clause"}}) as get:
            component = scanner._python_component(package, {})
        get.assert_called_once_with("https://pypi.org/pypi/torch/2.14.0/json")
        self.assertEqual(component.owner, "Third-Party")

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


if __name__ == "__main__":
    unittest.main()
