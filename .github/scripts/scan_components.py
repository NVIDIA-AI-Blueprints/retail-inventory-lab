# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a reviewable component inventory from this workspace's actual dependency sources.

Adapted from the bp-legal workflow. Registry metadata is evidence for review, not
an OSRB approval or a substitute for the nSpect bill of materials.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from third_party_notices import render as _render_notices

_ROOT = Path(__file__).resolve().parents[2]
_REPO = os.environ.get("GITHUB_REPOSITORY", "NVIDIA-AI-Blueprints/retail-inventory-lab")
_BASE = f"https://github.com/{_REPO}/blob/main"
_NPM_REFERENCE = re.compile(r"(?:cdn\.jsdelivr\.net/npm/|[\"'])(@[^/\s\"']+/[^@/\s\"']+|[\w.-]+)@([\w.^~+-]+)")


@dataclass(frozen=True)
class _Component:
    owner: str
    category: str
    name: str
    version: str
    url: str
    license: str
    evidence: str
    usage: str
    notice_files: tuple[str, ...] = ()
    attribution: str = ""


def _get_json(url: str) -> dict:
    # Fail on transport errors so a temporary outage cannot overwrite a good report.
    request = urllib.request.Request(url, headers={"User-Agent": "inventory-lab-component-inventory/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _license(info: dict) -> str:
    # Keep compound SPDX expressions intact; never infer a BSD variant from a classifier.
    expression = info.get("license_expression")
    if expression:
        return str(expression)
    value = info.get("license") or ""
    if isinstance(value, dict):
        value = value.get("type", "")
    if value and len(value) < 160 and "\n" not in value:
        return str(value)
    classifiers = [item.rsplit(" :: ", 1)[-1] for item in info.get("classifiers", []) if item.startswith("License :: ")]
    if classifiers:
        return " / ".join(classifiers)
    return "See project page" if value else "Unknown"


def _python_component(
    package: dict,
    direct: dict[str, list[str]],
    overrides: dict[tuple[str, str], dict] | None = None,
    notice_overrides: dict[tuple[str, str], tuple[str, ...]] | None = None,
) -> _Component:
    # Query the locked release, never the latest package release.
    name, version = package["name"], package["version"]
    metadata = f"https://pypi.org/pypi/{name}/{version}/json"
    usage = "; ".join(direct.get(name, ["Transitive dependency in a project uv.lock"]))
    try:
        info = _get_json(metadata)["info"]
        license_name = _license(info)
        attribution = str(
            info.get("author")
            or info.get("maintainer")
            or info.get("author_email")
            or info.get("maintainer_email")
            or ""
        ).strip()
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        license_name = "Unknown"
        attribution = ""

    # Reviewed evidence applies only to the exact package version in the catalog.
    evidence = metadata
    override = (overrides or {}).get((name, version))
    if override:
        license_name = override["license"]
        evidence = override["evidence"]

    # CUDA wheels may be sourced from PyTorch's own index, with distinct bundled contents.
    registry = package["source"].get("registry", "")
    if registry != "https://pypi.org/simple":
        usage += f"; custom index {registry}; verify wheel licenses in nSpect"
    nvidia_prefixes = (
        "cuda-",
        "cudf-",
        "cuopt-",
        "libcudf-",
        "libcuopt-",
        "libkvikio-",
        "libraft-",
        "librmm-",
        "nvidia-",
        "pylibcudf-",
        "pylibraft-",
        "rmm-",
    )
    nvidia_names = {"numba-cuda", "numba-cuda-mlir", "nvtx", "rapids-logger"}
    owner = "NVIDIA" if name.startswith(nvidia_prefixes) or name in nvidia_names else "Third-Party"
    return _Component(
        owner,
        "Python",
        name,
        version,
        f"https://pypi.org/project/{name}/{version}/",
        license_name,
        evidence,
        usage,
        (notice_overrides or {}).get((name, version), ()),
        attribution,
    )


def _node_component(item: tuple[tuple[str, str], list[str]]) -> _Component:
    # Record the declared selector alongside its current resolution when it floats.
    (name, selector), paths = item
    version_selector = selector
    if selector != "latest" and not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][\w.-]+)?", selector):
        resolution = _get_json(f"https://data.jsdelivr.com/v1/package/resolve/npm/{name}@{selector}")
        version_selector = resolution["version"]
        if not version_selector:
            raise ValueError(f"Cannot resolve npm selector {name}@{selector}")
    metadata = f"https://registry.npmjs.org/{urllib.parse.quote(name, safe='')}/{version_selector}"
    info = _get_json(metadata)
    resolved = info["version"]
    metadata = f"https://registry.npmjs.org/{urllib.parse.quote(name, safe='')}/{resolved}"
    version = selector if selector == resolved else f"{selector} -> {resolved} (UNPINNED)"
    return _Component(
        "Third-Party",
        "Node.js",
        name,
        version,
        f"https://www.npmjs.com/package/{name}/v/{resolved}",
        _license(info),
        metadata,
        "; ".join(f"[{path}]({_BASE}/{path})" for path in sorted(set(paths))),
    )


def _discover(root: Path) -> tuple[list[dict], dict[str, list[str]], dict[tuple[str, str], list[str]]]:
    # Use tracked files only: local environments, caches, and experiments are not release inputs.
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    direct: dict[str, list[str]] = {}
    node: dict[tuple[str, str], list[str]] = {}
    for path in filter(None, tracked):
        file = root / path
        if file.name == "pyproject.toml":
            data = tomllib.loads(file.read_text())
            groups = {"runtime": data.get("project", {}).get("dependencies", [])}
            groups.update(data.get("project", {}).get("optional-dependencies", {}))
            groups["build"] = data.get("build-system", {}).get("requires", [])
            for group, requirements in groups.items():
                for requirement in requirements:
                    name = re.match(r"[A-Za-z0-9_.-]+", requirement)
                    if name:
                        normalized = re.sub(r"[-_.]+", "-", name.group()).lower()
                        direct.setdefault(normalized, []).append(f"{path}: {group} ({requirement})")
        if path.startswith("inventory-arena/inventory_arena/") and file.suffix in {".html", ".py"}:
            for name, selector in _NPM_REFERENCE.findall(file.read_text()):
                node.setdefault((name, selector), []).append(path)

    # Include every tracked examples environment and preserve alternate package versions.
    locked: dict[tuple[str, str, str], dict] = {}
    locked_names: set[str] = set()
    lock_paths = [
        "uv.lock",
        *sorted(path for path in tracked if path.startswith("examples/") and path.endswith("/uv.lock")),
    ]
    for lock_path in lock_paths:
        lock = tomllib.loads((root / lock_path).read_text())
        for package in lock["package"]:
            locked_names.add(package["name"])
            if not {"editable", "virtual"}.intersection(package["source"]):
                key = (package["name"], package["version"], json.dumps(package["source"], sort_keys=True))
                locked[key] = package
    packages = list(locked.values())
    missing = set(direct) - locked_names
    if missing:
        raise ValueError(f"Declared dependencies missing from uv.lock: {sorted(missing)}")
    return packages, direct, node


def _render(components: list[_Component]) -> str:
    # Keep the component list in the bp-legal skill's prescribed bullet format.
    lines = [
        "# Component List",
        "",
        "> Generated by `.github/scripts/scan_components.py` and the component-list GitHub Action. "
        "Do not edit manually.",
        "",
    ]
    for owner in ("NVIDIA", "Third-Party"):
        lines += [f"## {owner} Components", ""]
        for category in ("Source", "GitHub", "Models & NIMs", "Containers", "Python", "Node.js"):
            rows = [entry for entry in components if entry.owner == owner and entry.category == category]
            if not rows:
                continue
            lines += [f"### {category}", ""]
            for entry in sorted(rows, key=lambda row: (row.name.lower(), row.version)):
                if entry.license == "Unknown":
                    lines.append(f"- [{entry.name}]({entry.url}) (Unknown)")
                else:
                    lines.append(f"- [{entry.name}]({entry.url}) ([{entry.license}]({entry.evidence}))")
            lines.append("")
    return "\n".join(lines)


def _main() -> None:
    # Load the small reviewed catalog for components outside package manifests.
    catalog = tomllib.loads((_ROOT / ".github/component-sources.toml").read_text())
    components = [_Component(**entry) for entry in catalog["component"]]
    overrides = {(entry["name"], entry["version"]): entry for entry in catalog.get("python-license", [])}
    notice_overrides = {
        (entry["name"], entry["version"]): tuple(entry["files"]) for entry in catalog.get("python-notice", [])
    }
    packages, direct, node = _discover(_ROOT)

    # Read NVIDIA source versions and license declarations from the manifests on every run.
    members = tomllib.loads((_ROOT / "pyproject.toml").read_text())["tool"]["uv"]["workspace"]["members"]
    for member in [*members, "examples"]:
        project = tomllib.loads((_ROOT / member / "pyproject.toml").read_text())["project"]
        license_name = project["license"]
        if isinstance(license_name, dict):
            license_name = license_name.get("text", f"See {license_name.get('file', 'LICENSE')}")
        components.append(
            _Component(
                "NVIDIA",
                "Source",
                project["name"],
                project["version"],
                f"https://github.com/{_REPO}/tree/main/{member}",
                str(license_name),
                f"{_BASE}/{member}/pyproject.toml",
                "NVIDIA-authored workspace source; also review the root LICENSE.",
            )
        )

    # Fetch independent release metadata concurrently without installing or executing dependencies.
    with ThreadPoolExecutor(max_workers=8) as executor:
        components.extend(
            executor.map(lambda package: _python_component(package, direct, overrides, notice_overrides), packages)
        )
        components.extend(executor.map(_node_component, sorted(node.items())))

    # Render both review artifacts before writing either one.
    output = _ROOT / "COMPONENTS.md"
    notices = _ROOT / "THIRD-PARTY.md"
    notice_text = _render_notices(components, notices.read_text() if notices.exists() else "")
    output.write_text(_render(components))
    notices.write_text(notice_text)
    print(
        f"Generated {output.name} and {notices.name}: {len(packages)} Python package/version entries, "
        f"{len(node)} npm references, {len(catalog['component'])} catalog entries."
    )


if __name__ == "__main__":
    _main()
