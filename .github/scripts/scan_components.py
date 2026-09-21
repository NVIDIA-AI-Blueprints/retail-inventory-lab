"""Generate a reviewable component inventory from this workspace's actual dependency sources.

Adapted from the bp-legal workflow. Registry metadata is evidence for review, not
an OSRB approval or a substitute for the nSpect bill of materials.
"""

from __future__ import annotations

import hashlib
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
    return "REVIEW: full license text in metadata" if value else "REVIEW: license not identified in registry metadata"


def _python_component(package: dict, direct: dict[str, list[str]]) -> _Component:
    # Query the locked release, never the latest package release.
    name, version = package["name"], package["version"]
    metadata = f"https://pypi.org/pypi/{name}/{version}/json"
    usage = "; ".join(direct.get(name, ["Transitive dependency in uv.lock"]))
    try:
        info = _get_json(metadata)["info"]
        license_name = _license(info)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        license_name = "REVIEW: locked release unavailable on PyPI"

    # CUDA wheels may be sourced from PyTorch's own index, with distinct bundled contents.
    registry = package["source"].get("registry", "")
    if registry != "https://pypi.org/simple":
        usage += f"; custom index {registry}; verify wheel licenses in nSpect"
    owner = "NVIDIA" if name.startswith("nvidia-") or name == "cuda-toolkit" else "Third-Party"
    return _Component(
        owner, "Python", name, version, f"https://pypi.org/project/{name}/{version}/", license_name, metadata, usage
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
        if path.startswith("agent/src/") and file.suffix in {".html", ".py"}:
            for name, selector in _NPM_REFERENCE.findall(file.read_text()):
                node.setdefault((name, selector), []).append(path)

    # Preserve alternate versions for platform/Python markers and all optional dependency groups.
    lock = tomllib.loads((root / "uv.lock").read_text())
    packages = [package for package in lock["package"] if "editable" not in package["source"]]
    missing = set(direct) - {package["name"] for package in packages}
    if missing:
        raise ValueError(f"Declared dependencies missing from uv.lock: {sorted(missing)}")
    return packages, direct, node


def _render(components: list[_Component], lock_digest: str) -> str:
    # Escape registry-supplied text before placing it in Markdown tables.
    def cell(value: str) -> str:
        return value.replace("|", "&#124;").replace("\n", " ").replace("\r", " ")

    lines = [
        "# Component List",
        "",
        "> Generated by `.github/scripts/scan_components.py` and the component-list GitHub Action. "
        "Do not edit manually.",
        "",
        "This inventory supports OSRB and Legal review; it does not record approval. License values are registry "
        "declarations, with evidence links for the reviewer.",
        "",
        "Scope: both workspace packages; every external package/version in `uv.lock`, including optional, development, "
        "transitive, and platform-specific entries; browser CDN libraries; ACP adapters; and explicitly cataloged "
        "models/tools. A lockfile entry is not proof that a component ships on every platform.",
        "",
        "Coverage limits: bundled native libraries, OS packages, npm transitive dependencies, externally installed "
        "agents, and user-selected models require reconciliation with the release artifact's nSpect/SBOM. "
        "No container or model weights are included in this repository.",
        "",
        "Regenerate: `uv run --no-project python .github/scripts/scan_components.py`.",
        "",
        f"Inventory lockfile SHA-256: `{lock_digest}`.",
        "",
        "See [maintenance and review notes](docs/component-inventory.md).",
        "",
        "## Review items",
        "",
        "- Confirm actual distribution, modifications, notices, and OSRB request coverage; permissive metadata alone "
        "does not establish self-checkout eligibility.",
        "- Entries marked REVIEW or UNPINNED need follow-up. Compound or ambiguous license labels need review.",
        "",
    ]
    if any("Proprietary" in entry.license for entry in components if entry.category == "Source"):
        lines += [
            "- Package metadata declares Proprietary; reconcile it with the repository LICENSE before release.",
            "",
        ]
    for owner in ("NVIDIA", "Third-Party"):
        lines += [f"## {owner} Components", ""]
        for category in ("Source", "GitHub", "Models & NIMs", "Containers", "Python", "Node.js"):
            rows = [entry for entry in components if entry.owner == owner and entry.category == category]
            if not rows:
                continue
            lines += [
                f"### {category}",
                "",
                "| Component | Version / selector | License / evidence | Use / source |",
                "| --- | --- | --- | --- |",
            ]
            for entry in sorted(rows, key=lambda row: (row.name.lower(), row.version)):
                lines.append(
                    f"| [{cell(entry.name)}]({entry.url}) | {cell(entry.version)} | "
                    f"[{cell(entry.license)}]({entry.evidence}) | {cell(entry.usage)} |"
                )
            lines.append("")
    return "\n".join(lines)


def _main() -> None:
    # Load the small reviewed catalog for components outside package manifests.
    catalog = tomllib.loads((_ROOT / ".github/component-sources.toml").read_text())
    components = [_Component(**entry) for entry in catalog["component"]]
    packages, direct, node = _discover(_ROOT)

    # Read NVIDIA source versions and license declarations from the manifests on every run.
    for member in tomllib.loads((_ROOT / "pyproject.toml").read_text())["tool"]["uv"]["workspace"]["members"]:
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
        components.extend(executor.map(lambda package: _python_component(package, direct), packages))
        components.extend(executor.map(_node_component, sorted(node.items())))

    # Replace the artifact only after every query has succeeded.
    output = _ROOT / "COMPONENTS.md"
    digest = hashlib.sha256((_ROOT / "uv.lock").read_bytes()).hexdigest()
    output.write_text(_render(components, digest))
    print(
        f"Generated {output.name}: {len(packages)} Python package/version entries, "
        f"{len(node)} npm references, {len(catalog['component'])} catalog entries."
    )


if __name__ == "__main__":
    _main()
