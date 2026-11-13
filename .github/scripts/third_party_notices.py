# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render package-specific copyright and license texts for third-party components."""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

_CACHE = Path.home() / ".cache/uv/archive-v0"
_MAX_ARCHIVE_BYTES = 30_000_000
_BLOCK = re.compile(
    r"<!-- notice:start (?P<key>\S+) sha256=(?P<digest>[0-9a-f]{64}) -->\n"
    r"(?P<body>.*?)<!-- notice:end -->\n",
    re.DOTALL,
)
_LICENSE_NAME = re.compile(r"^(?:licen[cs]e|copying|notice|copyright|authors)(?:[._-].*)?$", re.IGNORECASE)
_RENDERED_FILE = re.compile(
    r"^#{3,4} (?P<name>[^\n]+)\n\nSource: (?P<source>[^\n]+)\n\n"
    r"(?P<fence>`{4,})text\n(?P<text>.*?)(?P=fence)\n\n",
    re.MULTILINE | re.DOTALL,
)
_ATTRIBUTION_NAME = re.compile(r"^(?:authors|notice)(?:[._-].*)?$", re.IGNORECASE)
_COPYRIGHT_LINE = re.compile(
    r"^\s*(?:(?://|#|/\*|\*|;|<!--)\s*)?(?:SPDX-FileCopyrightText:\s*)?"
    r"Copyright\s*(?:\([Cc]\)|©|\d{4}|:|by\b).*$",
    re.IGNORECASE,
)


class _Component(Protocol):
    """Fields needed from the component inventory."""

    owner: str
    category: str
    name: str
    version: str
    url: str
    license: str
    evidence: str
    notice_files: tuple[str, ...]
    attribution: str


@dataclass(frozen=True)
class _NoticeFile:
    """One verbatim attribution or license document from an upstream release."""

    name: str
    text: str
    source: str


def _fetch(url: str) -> bytes:
    """Fetch a bounded upstream text file or package archive."""
    request = urllib.request.Request(url, headers={"User-Agent": "inventory-lab-third-party-notices/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        size = response.headers.get("Content-Length")
        if size and int(size) > _MAX_ARCHIVE_BYTES:
            raise ValueError(f"Notice source exceeds {_MAX_ARCHIVE_BYTES} bytes: {url}")
        data = response.read(_MAX_ARCHIVE_BYTES + 1)
    if len(data) > _MAX_ARCHIVE_BYTES:
        raise ValueError(f"Notice source exceeds {_MAX_ARCHIVE_BYTES} bytes: {url}")
    return data


def _decode(data: bytes, source: str) -> str:
    """Decode license documents without silently dropping bytes."""
    if b"\x00" in data:
        raise ValueError(f"Binary notice source: {source}")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _is_notice_path(name: str) -> bool:
    """Keep release notice documents and skip similarly named source modules."""
    parts = Path(name).parts
    basename = parts[-1]
    in_license_dir = any(part.lower() == "licenses" for part in parts)
    near_root = len(parts) <= 3
    return (
        in_license_dir or (near_root and _LICENSE_NAME.match(basename) is not None)
    ) and not basename.lower().endswith((".py", ".json", ".toml"))


def _archive_files(data: bytes, url: str) -> list[_NoticeFile]:
    """Read notice files from a wheel, source archive, or npm tarball."""
    files: list[_NoticeFile] = []
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = [(name, archive.read(name)) for name in archive.namelist() if _is_notice_path(name)]
    elif url.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            members = [
                (member.name, extracted.read())
                for member in archive.getmembers()
                if member.isfile()
                and _is_notice_path(member.name)
                and (extracted := archive.extractfile(member)) is not None
            ]
    else:
        raise ValueError(f"Unsupported notice archive: {url}")

    # Copy only the documents that accompany the selected upstream release.
    for name, content in members:
        files.append(_NoticeFile(name, _decode(content, f"{url}#{name}"), f"{url}#{name}"))
    return files


def _cache_index() -> dict[tuple[str, str], Path]:
    """Find exact locked distributions already present in uv's extracted cache."""
    index: dict[tuple[str, str], Path] = {}
    if not _CACHE.is_dir():
        return index
    for path in _CACHE.glob("*/*.dist-info/METADATA"):
        try:
            dist = metadata.PathDistribution(path.parent)
            name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
            index[(name, dist.version)] = path.parent
        except (KeyError, ValueError):
            continue
    return index


def _cached_python_files(component: _Component, cache: dict[tuple[str, str], Path]) -> list[_NoticeFile]:
    """Read exact-version license files from a cached distribution."""
    path = cache.get((re.sub(r"[-_.]+", "-", component.name).lower(), component.version))
    if path is None:
        return []
    dist = metadata.PathDistribution(path)
    files: list[_NoticeFile] = []
    for file in dist.files or ():
        if not _is_notice_path(str(file)):
            continue
        full_path = dist.locate_file(file)
        if full_path.is_file():
            source = f"{component.url} ({file})"
            files.append(_NoticeFile(str(file), _decode(full_path.read_bytes(), source), source))
    return files


def _python_files(component: _Component, cache: dict[tuple[str, str], Path]) -> list[_NoticeFile]:
    """Get the release's own notice files, using a small upstream archive when uncached."""
    cached = _cached_python_files(component, cache)
    if cached:
        return cached
    if component.notice_files:
        return [_NoticeFile(Path(url).name, _decode(_fetch(url), url), url) for url in component.notice_files]

    # Download the smallest release archive with license files, bounded to avoid GPU wheels.
    url = f"https://pypi.org/pypi/{component.name}/{component.version}/json"
    with urllib.request.urlopen(url, timeout=30) as response:
        releases = json.load(response)["urls"]
    for release in sorted(releases, key=lambda item: item["size"]):
        if release["size"] > _MAX_ARCHIVE_BYTES:
            continue
        files = _archive_files(_fetch(release["url"]), release["url"])
        if files:
            return files
    raise ValueError(f"No exact-version notice text found for {component.name} {component.version}")


def _node_files(component: _Component) -> list[_NoticeFile]:
    """Read notices from the exact npm release resolved by the inventory."""
    version = component.url.rsplit("/v/", 1)[-1]
    url = f"https://registry.npmjs.org/{quote(component.name, safe='')}/{version}"
    with urllib.request.urlopen(url, timeout=30) as response:
        tarball = json.load(response)["dist"]["tarball"]
    return _archive_files(_fetch(tarball), tarball)


def _notice_files(component: _Component, cache: dict[tuple[str, str], Path]) -> list[_NoticeFile]:
    """Choose upstream evidence according to the component's origin."""
    if component.category == "Python":
        files = _python_files(component, cache)
    elif component.category == "Node.js":
        files = _node_files(component)
    else:
        files = [_NoticeFile(Path(url).name, _decode(_fetch(url), url), url) for url in component.notice_files]
    if not files:
        raise ValueError(f"No license or attribution text found for {component.name} {component.version}")
    return files


def _block_key(component: _Component) -> str:
    """Identify one reviewed version and source for incremental regeneration."""
    return quote(f"{component.category}|{component.name}|{component.version}|{component.url}", safe="")


def _previous_blocks(report: str) -> dict[str, str]:
    """Reuse verified exact-version notice text from the committed report."""
    blocks: dict[str, str] = {}
    for match in _BLOCK.finditer(report):
        body = match["body"]
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest != match["digest"]:
            raise ValueError(f"Notice text changed outside the generator: {match['key']}")
        blocks[match["key"]] = body
    return blocks


def _render_file(file: _NoticeFile) -> str:
    """Include complete upstream text with normalized line endings and whitespace."""
    fence = "`" * max(4, max((len(run) for run in re.findall(r"`+", file.text)), default=0) + 1)
    lines = [line.rstrip(" \t") for line in file.text.splitlines()]
    # Indent RST underlines that Git would otherwise mistake for merge markers.
    lines = [f" {line}" if line.startswith(("<<<<<<<", "=======", ">>>>>>>")) else line for line in lines]
    text = "\n".join(lines) + "\n"
    return f"#### {file.name}\n\nSource: {file.source}\n\n{fence}text\n{text}{fence}\n\n"


def _files_from_block(body: str) -> list[_NoticeFile]:
    """Recover complete upstream documents from a verified previous report."""
    files = [_NoticeFile(match["name"], match["text"], match["source"]) for match in _RENDERED_FILE.finditer(body)]
    if not files:
        raise ValueError("Verified notice block has no upstream documents")
    return files


def _copyright_statements(files: list[_NoticeFile]) -> list[str]:
    """Collect explicit copyright lines without treating registry contacts as owners."""
    statements: list[str] = []
    for file in files:
        for line in file.text.splitlines():
            if not _COPYRIGHT_LINE.match(line):
                continue
            # Exclude generic license-template instructions from the statement list.
            if "<year>" in line.lower() or "<name of author>" in line.lower():
                continue
            statements.append(line.strip())
    return list(dict.fromkeys(statements))


def _render_component(component: _Component, files: list[_NoticeFile]) -> str:
    """Use the notice-report section order while retaining complete source documents."""
    attribution_files = [file for file in files if _ATTRIBUTION_NAME.match(Path(file.name).name)]
    license_files = [file for file in files if file not in attribution_files] or files
    attribution = (f"Registry author/contact: {component.attribution}\n\n" if component.attribution else "") + "".join(
        _render_file(file) for file in attribution_files
    )
    attribution = attribution or "NA\n\n"
    copyright_lines = _copyright_statements(files)
    copyright_text = "\n".join(copyright_lines)
    copyrights = f"````text\n{copyright_text}\n````" if copyright_lines else "NA"
    return (
        f"## {component.name} {component.version} ({component.license})\n\n"
        f"Package: {component.url}\n\n"
        f"License reference: {component.evidence}\n\n"
        f"### Attribution Statements\n\n{attribution}"
        f"### Copyright Statements\n\n{copyrights}\n\n"
        f"### License Text\n\n" + "".join(_render_file(file) for file in license_files)
    )


def render(components: list[_Component], previous: str = "") -> str:
    """Generate a complete notice document, failing if any component lacks text."""
    third_party = sorted(
        (entry for entry in components if entry.owner == "Third-Party"),
        key=lambda entry: (entry.category, entry.name.lower(), entry.version),
    )
    old = _previous_blocks(previous)
    cache = _cache_index() if any(_block_key(entry) not in old for entry in third_party) else {}
    lines = [
        "# Third-Party Notices",
        "",
        "> Generated by `.github/scripts/scan_components.py`. Do not edit manually.",
        "",
        "Project: Inventory Simulation and Optimization Blueprint",
        "",
        "The listings may include components used to build or test the project that",
        "are not distributed. See [COMPONENTS.md](COMPONENTS.md) for the inventory.",
        "License and attribution documents below are copied from the stated upstream",
        "sources. Copyright lines are extracted from those documents and may refer to",
        "included subcomponents or license documents. Registry author/contact data",
        "is attribution metadata, not proof of copyright ownership.",
        "",
    ]
    missing: list[str] = []
    for component in third_party:
        key = _block_key(component)
        if key in old:
            files = _files_from_block(old[key])
        else:
            try:
                files = _notice_files(component, cache)
            except (ValueError, OSError) as error:
                missing.append(f"{component.name} {component.version}: {error}")
                continue
        body = _render_component(component, files)
        digest = hashlib.sha256(body.encode()).hexdigest()
        lines.append(f"<!-- notice:start {key} sha256={digest} -->\n{body}<!-- notice:end -->\n")
    if missing:
        raise ValueError("Missing exact-version notice documents:\n" + "\n".join(missing))
    return "\n".join(lines)
