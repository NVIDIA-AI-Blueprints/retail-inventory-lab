#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile the Markdown decision-policy corpus into an LLM-friendly JSONL graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote, urlparse

FRONTMATTER_BOUNDARY = "---"
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
WIKILINK_RE = re.compile(r"^\[\[([^|\]#]+)(?:#[^|\]]+)?(?:\|[^\]]+)?\]\]$")
RELATIONSHIP_PROPERTY_KEYS = {
    "depends_on",
    "part_of",
    "prerequisite_for",
    "related_to",
    "topic_index",
    "topic_page",
}

EXTERNAL_DOC_SOURCES = (
    {
        "kind": "torchrl",
        "canonical_netloc": "docs.pytorch.org",
        "netlocs": {"docs.pytorch.org"},
        "path_prefixes": ("/rl/",),
        "excluded_paths": {"/rl/", "/rl/stable/"},
        "relation": "torchrl_reference",
        "summary": "External TorchRL documentation reference.",
    },
    {
        "kind": "pytorch",
        "canonical_netloc": "docs.pytorch.org",
        "netlocs": {"docs.pytorch.org"},
        "path_prefixes": ("/docs/",),
        "excluded_paths": {"/docs/", "/docs/stable/"},
        "relation": "pytorch_reference",
        "summary": "External PyTorch documentation reference.",
    },
    {
        "kind": "scipy",
        "canonical_netloc": "docs.scipy.org",
        "netlocs": {"docs.scipy.org"},
        "path_prefixes": ("/doc/scipy/",),
        "excluded_paths": {"/doc/scipy/"},
        "relation": "scipy_reference",
        "summary": "External SciPy documentation reference.",
    },
    {
        "kind": "gymnasium",
        "canonical_netloc": "gymnasium.farama.org",
        "netlocs": {"gymnasium.farama.org", "www.gymnasium.farama.org"},
        "path_prefixes": ("/api/env",),
        "excluded_paths": set(),
        "relation": "gymnasium_reference",
        "summary": "External Gymnasium documentation reference.",
    },
)

SKILL_DIR = Path(__file__).resolve().parents[1]
CORPUS_ROOT = SKILL_DIR / "references" / "sequential-decision-analytics"
GRAPH_JSONL = SKILL_DIR / "references" / "sequential-decision-analytics.graph.jsonl"


def node_id(relative_path: Path) -> str:
    without_suffix = relative_path.with_suffix("").as_posix()
    return "sequential-decision-analytics:" + without_suffix


def split_frontmatter(text: str) -> tuple[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != FRONTMATTER_BOUNDARY:
        return "", text

    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == FRONTMATTER_BOUNDARY:
            frontmatter = "\n".join(lines[1:index])
            body = "\n".join(lines[index + 1 :])
            return frontmatter, body

    return "", text


def clean_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def parse_relationships(frontmatter: str) -> list[dict[str, str]]:
    relationships: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    in_relationships = False

    for raw_line in frontmatter.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue

        if not line.startswith(" ") and stripped.endswith(":"):
            in_relationships = stripped == "relationships:"
            continue

        if not in_relationships:
            continue

        if stripped.startswith("- "):
            if current:
                relationships.append(current)
            current = {}
            stripped = stripped[2:].strip()
            if ":" in stripped:
                key, value = stripped.split(":", 1)
                current[key.strip()] = clean_scalar(value)
            continue

        if current is not None and ":" in stripped:
            key, value = stripped.split(":", 1)
            current[key.strip()] = clean_scalar(value)

    if current:
        relationships.append(current)

    return [item for item in relationships if item.get("type") and item.get("target")]


def parse_obsidian_relationships(frontmatter: str) -> list[dict[str, str]]:
    relationships: list[dict[str, str]] = []
    current_key: str | None = None

    for raw_line in frontmatter.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue

        if not line.startswith(" ") and ":" in stripped:
            key, value = stripped.split(":", 1)
            key = key.strip()
            value = clean_scalar(value)
            current_key = key if key in RELATIONSHIP_PROPERTY_KEYS else None
            if current_key and value:
                relationships.append({"type": current_key, "target": value})
            continue

        if current_key and stripped.startswith("- "):
            target = clean_scalar(stripped[2:])
            if target:
                relationships.append({"type": current_key, "target": target})

    return relationships


def unique_relationships(relationships: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    unique: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for relationship in relationships:
        key = (relationship["type"], relationship["target"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(relationship)
    return unique


def wikilink_target(target: str) -> str | None:
    match = WIKILINK_RE.match(clean_scalar(target))
    if not match:
        return None
    return clean_scalar(match.group(1))


def iter_markdown_body_links(body: str) -> Iterable[dict[str, object]]:
    in_code = False
    for line_number, raw_line in enumerate(body.splitlines(), start=1):
        line = raw_line.rstrip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        for match in MARKDOWN_LINK_RE.finditer(line):
            yield {
                "label": match.group(1).strip(),
                "target": clean_scalar(match.group(2)),
                "line": line_number,
            }


def markdown_headings(body: str) -> list[dict[str, object]]:
    headings: list[dict[str, object]] = []
    for line_number, line in enumerate(body.splitlines(), start=1):
        match = HEADING_RE.match(line)
        if match:
            headings.append(
                {
                    "level": len(match.group(1)),
                    "title": match.group(2).strip(),
                    "line": line_number,
                }
            )
    return headings


def extract_title(headings: list[dict[str, object]], fallback: Path) -> str:
    for heading in headings:
        if heading["level"] == 1:
            return str(heading["title"])
    return fallback.with_suffix("").name.replace("-", " ").title()


def extract_section(body: str, heading_title: str) -> str:
    lines = body.splitlines()
    capture = False
    captured: list[str] = []

    for line in lines:
        match = HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            title = match.group(2).strip().lower()
            if capture and level <= 2:
                break
            capture = level == 2 and title == heading_title.lower()
            continue
        if capture:
            captured.append(line)

    paragraphs = []
    for block in "\n".join(captured).split("\n\n"):
        text = " ".join(part.strip() for part in block.splitlines()).strip()
        if text:
            paragraphs.append(text)

    return "\n\n".join(paragraphs)


def namespace_for(relative_path: Path) -> str:
    if relative_path.name == "index.md" and len(relative_path.parts) == 1:
        return "index"
    return relative_path.parts[0] if len(relative_path.parts) > 1 else "root"


def strip_anchor_and_query(target: str) -> str:
    return target.split("#", 1)[0].split("?", 1)[0]


def is_external_target(target: str) -> bool:
    parsed = urlparse(target)
    return bool(parsed.scheme and parsed.netloc)


def canonical_wikipedia_url(target: str) -> str | None:
    cleaned = unquote(strip_anchor_and_query(target))
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.netloc not in {"en.wikipedia.org", "www.en.wikipedia.org"}:
        return None
    if not parsed.path.startswith("/wiki/") or parsed.path == "/wiki/":
        return None
    return "https://en.wikipedia.org" + parsed.path


def canonical_documentation_reference(target: str) -> dict[str, str] | None:
    cleaned = unquote(strip_anchor_and_query(target))
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        return None
    for source in EXTERNAL_DOC_SOURCES:
        if parsed.netloc not in source["netlocs"]:
            continue
        if not any(parsed.path.startswith(prefix) for prefix in source["path_prefixes"]):
            continue
        if parsed.path in source["excluded_paths"]:
            return None
        return {
            "url": f"https://{source['canonical_netloc']}{parsed.path}",
            "kind": str(source["kind"]),
            "relation": str(source["relation"]),
            "summary": str(source["summary"]),
        }
    return None


def external_node_id(kind: str, url: str) -> str:
    parsed = urlparse(url)
    slug = parsed.path.strip("/").replace("/", "_")
    slug = re.sub(r"[^A-Za-z0-9_.%-]+", "_", slug).strip("_")
    if not slug:
        slug = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    return f"sequential-decision-analytics:{kind}/" + slug


def wikipedia_node_id(url: str) -> str:
    return external_node_id("wikipedia", url)


def documentation_node_id(kind: str, url: str) -> str:
    return external_node_id(kind, url)


def wikipedia_title(url: str, label: str) -> str:
    label = label.strip()
    if label and not label.startswith("http"):
        return label
    parsed = urlparse(url)
    slug = unquote(parsed.path.removeprefix("/wiki/"))
    return slug.replace("_", " ").strip() or url


def external_title(url: str, label: str) -> str:
    label = label.strip()
    if label and not label.startswith("http"):
        return label
    parsed = urlparse(url)
    slug = unquote(Path(parsed.path).stem)
    return slug.replace("_", " ").replace("-", " ").title() or url


def resolve_local_markdown(source: Path, target: str, root: Path) -> Path | None:
    wikilink = wikilink_target(target)
    if wikilink is not None:
        cleaned = strip_anchor_and_query(unquote(wikilink))
        if not cleaned:
            return None
        target_path = Path(cleaned)
        if target_path.suffix != ".md":
            target_path = target_path.with_suffix(".md")
        try:
            return (root / target_path).resolve().relative_to(root.resolve())
        except ValueError:
            return None

    cleaned = unquote(strip_anchor_and_query(target))
    if not cleaned or is_external_target(cleaned) or not cleaned.endswith(".md"):
        return None
    try:
        return (source.parent / cleaned).resolve().relative_to(root.resolve())
    except ValueError:
        return None


def edge_id(parts: Iterable[object]) -> str:
    raw = "|".join(str(part) for part in parts)
    return "edge:" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def build_graph(root: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    root = root.resolve()
    files = sorted(root.rglob("*.md"))
    known_paths = {path.resolve().relative_to(root) for path in files}

    nodes: list[dict[str, object]] = []
    edges: list[dict[str, object]] = []
    external_nodes: dict[str, dict[str, object]] = {}

    for path in files:
        relative_path = path.resolve().relative_to(root)
        text = path.read_text(encoding="utf-8")
        frontmatter, body = split_frontmatter(text)
        headings = markdown_headings(body)
        source_id = node_id(relative_path)

        nodes.append(
            {
                "type": "node",
                "id": source_id,
                "path": relative_path.as_posix(),
                "namespace": namespace_for(relative_path),
                "title": extract_title(headings, relative_path),
                "summary": extract_section(body, "Summary"),
                "headings": headings,
            }
        )

        relationships = unique_relationships(
            [
                *parse_obsidian_relationships(frontmatter),
                *parse_relationships(frontmatter),
            ]
        )
        frontmatter_target_paths: set[Path] = set()

        for ordinal, relationship in enumerate(relationships, start=1):
            target_path = resolve_local_markdown(path, relationship["target"], root)
            if target_path is None:
                target_id = relationship["target"]
                target_exists = False
                target_path_text = None
            else:
                target_id = node_id(target_path)
                target_exists = target_path in known_paths
                target_path_text = target_path.as_posix()
                if target_exists:
                    frontmatter_target_paths.add(target_path)

            edges.append(
                {
                    "type": "edge",
                    "id": edge_id((source_id, relationship["type"], target_id, "frontmatter", ordinal)),
                    "source": source_id,
                    "target": target_id,
                    "relation": relationship["type"],
                    "origin": "frontmatter",
                    "source_path": relative_path.as_posix(),
                    "target_path": target_path_text,
                    "target_exists": target_exists,
                }
            )

        body_link_targets: set[Path] = set()
        body_external_targets: set[str] = set()
        for ordinal, body_link in enumerate(iter_markdown_body_links(body), start=1):
            raw_target = str(body_link["target"])
            target_path = resolve_local_markdown(path, raw_target, root)
            if target_path is not None:
                if (
                    target_path == relative_path
                    or target_path not in known_paths
                    or target_path in frontmatter_target_paths
                    or target_path in body_link_targets
                ):
                    continue

                body_link_targets.add(target_path)
                target_id = node_id(target_path)
                edges.append(
                    {
                        "type": "edge",
                        "id": edge_id((source_id, "body_link", target_id, "markdown_body", ordinal)),
                        "source": source_id,
                        "target": target_id,
                        "relation": "body_link",
                        "origin": "markdown_body",
                        "source_path": relative_path.as_posix(),
                        "target_path": target_path.as_posix(),
                        "target_exists": True,
                        "label": body_link["label"],
                        "source_line": body_link["line"],
                    }
                )
                continue

            wikipedia_url = canonical_wikipedia_url(raw_target)
            documentation_reference = canonical_documentation_reference(raw_target)
            if wikipedia_url is not None:
                external_url = wikipedia_url
                external_kind = "wikipedia"
                relation = "wikipedia_reference"
                target_id = wikipedia_node_id(external_url)
                title = wikipedia_title(external_url, str(body_link["label"]))
                summary = "External Wikipedia reference."
            elif documentation_reference is not None:
                external_url = documentation_reference["url"]
                external_kind = documentation_reference["kind"]
                relation = documentation_reference["relation"]
                target_id = documentation_node_id(external_kind, external_url)
                title = external_title(external_url, str(body_link["label"]))
                summary = documentation_reference["summary"]
            else:
                continue

            if external_url in body_external_targets:
                continue

            body_external_targets.add(external_url)
            external_nodes.setdefault(
                external_url,
                {
                    "type": "node",
                    "id": target_id,
                    "path": external_url,
                    "namespace": "external",
                    "title": title,
                    "summary": summary,
                    "headings": [],
                    "external": True,
                    "external_url": external_url,
                    "external_kind": external_kind,
                },
            )
            edges.append(
                {
                    "type": "edge",
                    "id": edge_id((source_id, relation, target_id, "markdown_body", ordinal)),
                    "source": source_id,
                    "target": target_id,
                    "relation": relation,
                    "origin": "markdown_body",
                    "source_path": relative_path.as_posix(),
                    "target_path": external_url,
                    "target_exists": True,
                    "label": body_link["label"],
                    "source_line": body_link["line"],
                }
            )

    return [*nodes, *sorted(external_nodes.values(), key=lambda item: str(item["title"]).lower())], edges


def write_jsonl(records: Iterable[dict[str, object]], output: Path | None) -> None:
    lines = [json.dumps(record, ensure_ascii=True, sort_keys=True) for record in records]
    payload = "\n".join(lines) + "\n"
    if output is None:
        sys.stdout.write(payload)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=CORPUS_ROOT,
        help="Markdown corpus root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=GRAPH_JSONL,
        help="JSONL graph output path. Use '-' for stdout.",
    )
    args = parser.parse_args()

    nodes, edges = build_graph(args.root)
    records = [*nodes, *edges]
    output = None if str(args.output) == "-" else args.output
    write_jsonl(records, output)

    missing_targets = sum(1 for edge in edges if edge["target_exists"] is False)
    print(
        f"wrote {len(nodes)} nodes and {len(edges)} edges"
        + (f" to {output}" if output is not None else "")
        + (f"; {missing_targets} missing targets" if missing_targets else ""),
        file=sys.stderr,
    )
    return 0 if missing_targets == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
