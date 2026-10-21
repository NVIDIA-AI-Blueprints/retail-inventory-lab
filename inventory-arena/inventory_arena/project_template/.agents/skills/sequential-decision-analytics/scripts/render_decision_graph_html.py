#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the bundled sequential-decision-analytics graph as static HTML.

This script is intentionally hardcoded to this skill's resources:

- Markdown corpus:
  ../references/sequential-decision-analytics/
- Compiled graph:
  ../references/sequential-decision-analytics.graph.jsonl
- HTML output:
  ../references/sequential-decision-analytics-html/

It uses only the Python standard library so it can run in minimal Python
environments.
"""

from __future__ import annotations

import html
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import TypedDict
from urllib.parse import unquote, urlparse

SKILL_DIR = Path(__file__).resolve().parents[1]
CORPUS_ROOT = SKILL_DIR / "references" / "sequential-decision-analytics"
GRAPH_JSONL = SKILL_DIR / "references" / "sequential-decision-analytics.graph.jsonl"
OUTPUT_DIR = SKILL_DIR / "references" / "sequential-decision-analytics-html"

FRONTMATTER_BOUNDARY = "---"
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
STRONG_RE = re.compile(r"\*\*([^*]+)\*\*")
EM_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")


class _GraphNode(TypedDict):
    """One browser graph node."""

    id: str
    title: str
    path: str
    namespace: str
    summary: str
    url: str
    color: str
    external: bool
    externalKind: str
    icon: str


class _VisualEdge(TypedDict):
    """Accumulated relationships for one undirected node pair."""

    source: str
    target: str
    relations: set[str]
    origins: set[str]
    directions: set[tuple[str, str]]


class _GraphEdge(TypedDict):
    """One serialized browser graph edge."""

    id: str
    source: str
    target: str
    relation: str
    origin: str
    bidirectional: bool
    bodyOnly: bool
    externalReference: bool
    indexLink: bool


def split_frontmatter(text: str) -> tuple[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != FRONTMATTER_BOUNDARY:
        return "", text
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == FRONTMATTER_BOUNDARY:
            return "\n".join(lines[1:index]), "\n".join(lines[index + 1 :])
    return "", text


def load_graph() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if not GRAPH_JSONL.exists():
        raise FileNotFoundError(f"{GRAPH_JSONL} does not exist. Run compile_decision_graph.py first.")

    nodes: list[dict[str, object]] = []
    edges: list[dict[str, object]] = []
    for line in GRAPH_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("type") == "node":
            nodes.append(record)
        elif record.get("type") == "edge":
            edges.append(record)
    return nodes, edges


def is_external_target(target: str) -> bool:
    parsed = urlparse(target)
    return bool(parsed.scheme and parsed.netloc)


def is_external_node(node: dict[str, object]) -> bool:
    return bool(node.get("external"))


def strip_anchor_and_query(target: str) -> tuple[str, str]:
    anchor = ""
    if "#" in target:
        target, anchor = target.split("#", 1)
        anchor = "#" + anchor
    target = target.split("?", 1)[0]
    return target, anchor


def markdown_path_to_html(relative_md: str | Path) -> Path:
    path = Path(relative_md)
    return path.with_suffix(".html")


def output_path_for_markdown(relative_md: str | Path) -> Path:
    return OUTPUT_DIR / markdown_path_to_html(relative_md)


def relative_url(from_page: Path, to_page: Path) -> str:
    return Path(os.path.relpath(to_page, start=from_page.parent)).as_posix()


def url_for_node(node: dict[str, object], current_page: Path) -> str:
    if is_external_node(node):
        return str(node.get("external_url") or node.get("path", ""))
    return relative_url(current_page, output_path_for_markdown(str(node["path"])))


def rewrite_markdown_link(source_md: Path, current_html: Path, target: str) -> str:
    if is_external_target(target):
        return target

    stripped, anchor = strip_anchor_and_query(unquote(target))
    if not stripped.endswith(".md"):
        return target

    resolved = (CORPUS_ROOT / source_md.parent / stripped).resolve()
    try:
        target_relative_md = resolved.relative_to(CORPUS_ROOT.resolve())
    except ValueError:
        return target

    target_html = output_path_for_markdown(target_relative_md)
    return relative_url(current_html, target_html) + anchor


def inline_markdown(text: str, source_md: Path, current_html: Path) -> str:
    pieces: list[str] = []
    last = 0
    for match in MARKDOWN_LINK_RE.finditer(text):
        pieces.append(_inline_no_links(text[last : match.start()]))
        label = _inline_no_links(match.group(1))
        href = html.escape(rewrite_markdown_link(source_md, current_html, match.group(2)))
        pieces.append(f'<a href="{href}">{label}</a>')
        last = match.end()
    pieces.append(_inline_no_links(text[last:]))
    return "".join(pieces)


def _inline_no_links(text: str) -> str:
    escaped = html.escape(text)
    escaped = INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = STRONG_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = EM_RE.sub(r"<em>\1</em>", escaped)
    return escaped


def heading_id(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "section"


def markdown_to_html(markdown: str, source_md: Path, current_html: Path) -> str:
    _frontmatter, body = split_frontmatter(markdown)
    blocks: list[str] = []
    paragraph: list[str] = []
    list_items: list[str] = []
    in_code = False
    code_lang = ""
    code_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            text = " ".join(line.strip() for line in paragraph)
            blocks.append(f"<p>{inline_markdown(text, source_md, current_html)}</p>")
            paragraph = []

    def flush_list() -> None:
        nonlocal list_items
        if list_items:
            items = "\n".join(f"<li>{item}</li>" for item in list_items)
            blocks.append(f"<ul>\n{items}\n</ul>")
            list_items = []

    def flush_code() -> None:
        nonlocal code_lines, code_lang
        lang_class = f' class="language-{html.escape(code_lang)}"' if code_lang else ""
        code = html.escape("\n".join(code_lines))
        blocks.append(f"<pre><code{lang_class}>{code}</code></pre>")
        code_lines = []
        code_lang = ""

    for raw_line in body.splitlines():
        line = raw_line.rstrip()

        if line.startswith("```"):
            if in_code:
                flush_code()
                in_code = False
            else:
                flush_paragraph()
                flush_list()
                in_code = True
                code_lang = line[3:].strip()
            continue

        if in_code:
            code_lines.append(raw_line)
            continue

        if not line.strip():
            flush_paragraph()
            flush_list()
            continue

        heading = HEADING_RE.match(line)
        if heading:
            flush_paragraph()
            flush_list()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            ident = heading_id(title)
            rendered = inline_markdown(title, source_md, current_html)
            blocks.append(f'<h{level} id="{ident}">{rendered}</h{level}>')
            continue

        if line.startswith("- "):
            flush_paragraph()
            item = inline_markdown(line[2:].strip(), source_md, current_html)
            list_items.append(item)
            continue

        paragraph.append(line)

    if in_code:
        flush_code()
    flush_paragraph()
    flush_list()
    return "\n".join(blocks)


def group_nodes_by_namespace(nodes: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for node in nodes:
        grouped[str(node.get("namespace", "root"))].append(node)
    for namespace_nodes in grouped.values():
        namespace_nodes.sort(key=lambda item: str(item.get("title", "")).lower())
    return dict(sorted(grouped.items()))


def render_nav(nodes: list[dict[str, object]], current_page: Path) -> str:
    grouped = group_nodes_by_namespace([node for node in nodes if not is_external_node(node)])
    sections: list[str] = []
    for namespace, namespace_nodes in grouped.items():
        links = []
        for node in namespace_nodes:
            path = str(node["path"])
            url = url_for_node(node, current_page)
            title = html.escape(str(node.get("title", path)))
            links.append(f'<li><a href="{url}">{title}</a></li>')
        sections.append(
            f"<details open><summary>{html.escape(namespace)}</summary><ul>" + "\n".join(links) + "</ul></details>"
        )
    graph_url = relative_url(current_page, OUTPUT_DIR / "graph.html")
    index_url = relative_url(current_page, OUTPUT_DIR / "index.html")
    return (
        '<nav class="sidebar">'
        '<div class="brand">Sequential Decision Analytics</div>'
        f'<a class="home" href="{index_url}">Index</a>'
        f'<a class="home" href="{graph_url}">Graph</a>' + "\n".join(sections) + "</nav>"
    )


def render_shell(
    title: str,
    current_page: Path,
    nodes: list[dict[str, object]],
    body: str,
    main_class: str = "",
) -> str:
    main_class_attr = f' class="{html.escape(main_class)}"' if main_class else ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #f7f7f4;
      --panel: #ffffff;
      --ink: #1f2933;
      --muted: #5f6b7a;
      --line: #d9ded8;
      --accent: #256f6c;
      --accent-2: #7a4e18;
      --code: #eef2ee;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.55;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .layout {{ display: grid; grid-template-columns: 290px minmax(0, 1fr); min-height: 100vh; }}
    .sidebar {{
      background: #edf0eb;
      border-right: 1px solid var(--line);
      padding: 18px 16px;
      overflow: auto;
      max-height: 100vh;
      position: sticky;
      top: 0;
    }}
    .brand {{ font-weight: 700; margin-bottom: 12px; color: var(--accent-2); }}
    .home {{ display: inline-block; margin: 0 12px 16px 0; font-weight: 600; }}
    summary {{ cursor: pointer; font-weight: 650; margin-top: 12px; color: var(--muted); }}
    ul {{ padding-left: 20px; }}
    .sidebar ul {{ margin-top: 6px; padding-left: 16px; }}
    .sidebar li {{ margin: 4px 0; }}
    main {{ max-width: 980px; width: 100%; padding: 36px 44px 72px; }}
    main.graph-main {{
      max-width: none;
      height: 100vh;
      min-width: 0;
      overflow: hidden;
      padding: 12px;
    }}
    article {{
      background: var(--panel);
      border: 1px solid var(--line);
      padding: 34px 38px;
      box-shadow: 0 1px 2px rgba(0,0,0,.04);
    }}
    h1, h2, h3 {{ line-height: 1.2; }}
    h1 {{ margin-top: 0; font-size: 2rem; }}
    h2 {{ margin-top: 2rem; border-top: 1px solid var(--line); padding-top: 1.25rem; }}
    code {{ background: var(--code); padding: .1rem .25rem; border-radius: 4px; }}
    pre {{ background: #172026; color: #f6f8fa; padding: 16px; overflow: auto; }}
    pre code {{ background: transparent; padding: 0; }}
    .meta {{ color: var(--muted); font-size: .92rem; margin-bottom: 22px; }}
    .relation-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 18px; }}
    .relation-box {{ border: 1px solid var(--line); padding: 14px 16px; background: #fbfbf9; }}
    .relation-box h3 {{ margin: 0 0 8px; font-size: 1rem; }}
    .pill {{
      display: inline-block;
      border: 1px solid var(--line);
      padding: 2px 8px;
      margin: 2px 4px 2px 0;
      font-size: .82rem;
      color: var(--muted);
      background: #fbfbf9;
    }}
    .search {{
      width: 100%;
      border: 1px solid var(--line);
      padding: 10px 12px;
      margin: 12px 0 22px;
      font-size: 1rem;
    }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ text-align: left; border-bottom: 1px solid var(--line); padding: 8px; vertical-align: top; }}
    th {{ color: var(--muted); font-size: .9rem; }}
    .graph-stage {{
      border: 1px solid var(--line);
      background: linear-gradient(180deg, #fbfbf9 0%, #f1f4f0 100%);
      margin: 18px 0 22px;
      min-height: 620px;
      position: relative;
      overflow: hidden;
    }}
    .graph-toolbar {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
      margin: 10px 0 14px;
    }}
    .graph-controls {{
      border: 1px solid var(--line);
      background: #fbfbf9;
      padding: 14px;
      margin: 12px 0 16px;
    }}
    .control-row {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 10px;
      align-items: end;
      margin-top: 10px;
    }}
    .control {{
      display: grid;
      gap: 5px;
      color: var(--muted);
      font-size: .88rem;
    }}
    .control select,
    .control input[type="range"] {{
      width: 100%;
    }}
    .control select {{
      border: 1px solid var(--line);
      background: var(--panel);
      color: var(--ink);
      padding: 8px 9px;
      min-height: 38px;
    }}
    .graph-toolbar button {{
      border: 1px solid var(--line);
      background: var(--panel);
      color: var(--ink);
      padding: 8px 11px;
      cursor: pointer;
    }}
    .graph-toolbar button:hover {{ border-color: var(--accent); }}
    .graph-toolbar button:disabled {{ opacity: .5; cursor: not-allowed; }}
    .knowledge-graph {{ width: 100%; height: 680px; display: block; }}
    .graph-tooltip {{
      position: absolute;
      pointer-events: none;
      background: rgba(31, 41, 51, .94);
      color: #fff;
      padding: 8px 10px;
      max-width: 320px;
      font-size: .86rem;
      line-height: 1.35;
      opacity: 0;
      transform: translate(10px, 10px);
      z-index: 2;
    }}
    .graph-alert {{
      border: 1px solid var(--line);
      background: #fff8e8;
      color: #6b4e12;
      padding: 10px 12px;
      margin: 10px 0;
    }}
    .graph-page {{
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      gap: 10px;
      height: calc(100vh - 24px);
      min-width: 0;
    }}
    .graph-filter {{
      align-items: center;
      background: var(--panel);
      border: 1px solid var(--line);
      display: grid;
      gap: 8px;
      grid-template-columns:
        minmax(190px, 1.2fr) minmax(190px, 1fr) minmax(130px, .55fr)
        auto auto auto minmax(150px, .8fr);
      padding: 8px;
    }}
    .graph-filter .search {{
      font-size: .92rem;
      margin: 0;
      padding: 8px 10px;
    }}
    .graph-filter select {{
      border: 1px solid var(--line);
      background: var(--panel);
      color: var(--ink);
      min-height: 36px;
      padding: 7px 8px;
      width: 100%;
    }}
    .graph-filter button {{
      border: 1px solid var(--line);
      background: var(--panel);
      color: var(--ink);
      min-height: 36px;
      padding: 7px 10px;
      white-space: nowrap;
      cursor: pointer;
    }}
    .graph-filter button:hover {{ border-color: var(--accent); }}
    .graph-filter button:disabled {{ opacity: .5; cursor: not-allowed; }}
    .range-control {{
      align-items: center;
      color: var(--muted);
      display: grid;
      font-size: .84rem;
      gap: 3px;
      grid-template-columns: auto minmax(70px, 1fr) auto;
    }}
    .range-control input {{ width: 100%; }}
    .graph-status {{
      color: var(--muted);
      font-size: .84rem;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .graph-stage-full {{
      height: 100%;
      margin: 0;
      min-height: 0;
    }}
    .graph-stage-full .knowledge-graph {{
      height: 100%;
    }}
    @media (max-width: 760px) {{
      .layout {{ display: block; }}
      .sidebar {{ position: static; max-height: none; }}
      main {{ padding: 22px 16px 44px; }}
      main.graph-main {{ height: auto; overflow: visible; padding: 10px; }}
      .graph-page {{ height: 76vh; }}
      .graph-filter {{ grid-template-columns: 1fr; }}
      article {{ padding: 24px 20px; }}
    }}
  </style>
</head>
<body>
  <div class="layout">
    {render_nav(nodes, current_page)}
    <main{main_class_attr}>{body}</main>
  </div>
</body>
</html>
"""


def edge_target_link(edge: dict[str, object], current_page: Path, nodes_by_path: dict[str, dict[str, object]]) -> str:
    target_path = edge.get("target_path")
    if isinstance(target_path, str) and target_path in nodes_by_path:
        node = nodes_by_path[target_path]
        url = url_for_node(node, current_page)
        return f'<a href="{url}">{html.escape(str(node.get("title", target_path)))}</a>'
    return html.escape(str(edge.get("target", "")))


def render_relation_box(
    heading: str,
    edges: list[dict[str, object]],
    current_page: Path,
    nodes_by_path: dict[str, dict[str, object]],
) -> str:
    if not edges:
        return f'<div class="relation-box"><h3>{html.escape(heading)}</h3><p>None.</p></div>'
    items = []
    seen = set()
    for edge in edges:
        key = (edge.get("source"), edge.get("target"), edge.get("relation"), edge.get("label"))
        if key in seen:
            continue
        seen.add(key)
        relation = html.escape(str(edge.get("relation", "related_to")))
        link = edge_target_link(edge, current_page, nodes_by_path)
        items.append(f'<li>{link} <span class="pill">{relation}</span></li>')
    return f'<div class="relation-box"><h3>{html.escape(heading)}</h3><ul>' + "\n".join(items) + "</ul></div>"


def render_markdown_pages(nodes: list[dict[str, object]], edges: list[dict[str, object]]) -> None:
    nodes_by_path = {str(node["path"]): node for node in nodes}
    outgoing_by_path: dict[str, list[dict[str, object]]] = defaultdict(list)
    incoming_by_path: dict[str, list[dict[str, object]]] = defaultdict(list)

    for edge in edges:
        source_path = edge.get("source_path")
        target_path = edge.get("target_path")
        if isinstance(source_path, str):
            outgoing_by_path[source_path].append(edge)
        if isinstance(target_path, str):
            incoming_by_path[target_path].append(edge)

    for node in nodes:
        if is_external_node(node):
            continue
        relative_md = Path(str(node["path"]))
        source_path = CORPUS_ROOT / relative_md
        current_html = output_path_for_markdown(relative_md)
        current_html.parent.mkdir(parents=True, exist_ok=True)
        article_html = markdown_to_html(
            source_path.read_text(encoding="utf-8"),
            relative_md,
            current_html,
        )
        relation_html = (
            '<section class="relation-grid">'
            + render_relation_box(
                "Outgoing",
                outgoing_by_path[str(relative_md)],
                current_html,
                nodes_by_path,
            )
            + render_relation_box(
                "Backlinks",
                incoming_by_path[str(relative_md)],
                current_html,
                nodes_by_path,
            )
            + "</section>"
        )
        body = (
            "<article>"
            f'<div class="meta">{html.escape(str(node.get("namespace", "")))} / '
            f"{html.escape(str(node.get('path', '')))}</div>"
            + article_html
            + "<h2>Graph Links</h2>"
            + relation_html
            + "</article>"
        )
        title = str(node.get("title", relative_md.as_posix()))
        current_html.write_text(render_shell(title, current_html, nodes, body), encoding="utf-8")


def render_index(nodes: list[dict[str, object]], edges: list[dict[str, object]]) -> None:
    current_page = OUTPUT_DIR / "index.html"
    local_nodes = [node for node in nodes if not is_external_node(node)]
    external_count = len(nodes) - len(local_nodes)
    grouped = group_nodes_by_namespace(local_nodes)
    sections = []
    for namespace, namespace_nodes in grouped.items():
        rows = []
        for node in namespace_nodes:
            path = str(node["path"])
            url = url_for_node(node, current_page)
            rows.append(
                "<tr>"
                f'<td><a href="{url}">{html.escape(str(node.get("title", path)))}</a></td>'
                f"<td>{html.escape(path)}</td>"
                f"<td>{html.escape(str(node.get('summary', '')))}</td>"
                "</tr>"
            )
        sections.append(
            f"<h2>{html.escape(namespace)}</h2>"
            "<table><thead><tr><th>Title</th><th>Path</th><th>Summary</th></tr></thead>"
            "<tbody>" + "\n".join(rows) + "</tbody></table>"
        )
    body = (
        "<article>"
        "<h1>Sequential Decision Analytics</h1>"
        f"<p>This static site renders {len(local_nodes)} local knowledge nodes, "
        f"{external_count} external reference nodes, and {len(edges)} graph edges "
        "from the skill's bundled resources. External references are shown in the graph view "
        "and from the articles that link to them.</p>"
        '<p><a href="graph.html">Open the graph view</a></p>' + "\n".join(sections) + "</article>"
    )
    current_page.write_text(
        render_shell("Sequential Decision Analytics", current_page, nodes, body),
        encoding="utf-8",
    )


def render_graph(nodes: list[dict[str, object]], edges: list[dict[str, object]]) -> None:
    current_page = OUTPUT_DIR / "graph.html"
    nodes_by_path = {str(node["path"]): node for node in nodes}
    nodes_by_id = {str(node["id"]): node for node in nodes}
    node_ids = {str(node["id"]) for node in nodes}
    namespace_palette = [
        "#256f6c",
        "#7a4e18",
        "#5167a8",
        "#8a4f7d",
        "#4f7b3f",
        "#b45a37",
        "#62717f",
        "#ad8b2d",
        "#8f3f42",
    ]
    namespaces = sorted({str(node.get("namespace", "root")) for node in nodes if not is_external_node(node)})
    namespace_colors = {
        namespace: namespace_palette[index % len(namespace_palette)] for index, namespace in enumerate(namespaces)
    }
    external_color = "#8b949e"
    graph_nodes: list[_GraphNode] = []
    node_rows = []
    for node in sorted(nodes, key=lambda item: str(item.get("title", "")).lower()):
        path = str(node["path"])
        url = url_for_node(node, current_page)
        external = is_external_node(node)
        external_kind = str(node.get("external_kind", "")) if external else ""
        external_icon = (
            {
                "wikipedia": "W",
                "torchrl": "T",
                "pytorch": "T",
                "scipy": "S",
                "gymnasium": "G",
            }.get(external_kind, "")
            if external
            else ""
        )
        namespace = str(node.get("namespace", "root"))
        graph_nodes.append(
            {
                "id": str(node["id"]),
                "title": str(node.get("title", path)),
                "path": path,
                "namespace": namespace,
                "summary": str(node.get("summary", "")),
                "url": url,
                "color": external_color if external else namespace_colors[namespace],
                "external": external,
                "externalKind": external_kind,
                "icon": external_icon,
            }
        )
        node_rows.append(
            '<tr class="search-row">'
            f'<td><a href="{url}">{html.escape(str(node.get("title", path)))}</a></td>'
            f"<td>{html.escape(str(node.get('namespace', '')))}</td>"
            f"<td>{html.escape(path)}</td>"
            f"<td>{html.escape(str(node.get('summary', '')))}</td>"
            "</tr>"
        )

    edge_rows = []
    seen = set()
    visual_edges_by_pair: dict[tuple[str, str], _VisualEdge] = {}
    for edge in edges:
        key = (edge.get("source_path"), edge.get("target_path"), edge.get("relation"), edge.get("origin"))
        if key in seen:
            continue
        seen.add(key)
        source_id = str(edge.get("source", ""))
        target_id = str(edge.get("target", ""))
        relation = str(edge.get("relation", ""))
        if source_id in node_ids and target_id in node_ids and source_id != target_id:
            pair_key = (source_id, target_id) if source_id < target_id else (target_id, source_id)
            visual_edge = visual_edges_by_pair.setdefault(
                pair_key,
                {
                    "source": source_id,
                    "target": target_id,
                    "relations": set(),
                    "origins": set(),
                    "directions": set(),
                },
            )
            visual_edge["relations"].add(relation)
            visual_edge["origins"].add(str(edge.get("origin", "")))
            visual_edge["directions"].add((source_id, target_id))
        source_path = str(edge.get("source_path", ""))
        source_node = nodes_by_path.get(source_path)
        source_label = source_path
        if source_node is not None:
            source_url = url_for_node(source_node, current_page)
            source_label = f'<a href="{source_url}">{html.escape(str(source_node.get("title", source_path)))}</a>'
        target_label = edge_target_link(edge, current_page, nodes_by_path)
        edge_rows.append(
            '<tr class="search-row">'
            f"<td>{source_label}</td>"
            f"<td>{html.escape(str(edge.get('relation', '')))}</td>"
            f"<td>{target_label}</td>"
            f"<td>{html.escape(str(edge.get('origin', '')))}</td>"
            "</tr>"
        )

    graph_edges: list[_GraphEdge] = []
    for visual_edge in visual_edges_by_pair.values():
        directions = visual_edge["directions"]
        source = str(visual_edge["source"])
        target = str(visual_edge["target"])
        source_node = nodes_by_id.get(source, {})
        target_node = nodes_by_id.get(target, {})
        source_path = str(source_node.get("path", ""))
        target_path = str(target_node.get("path", ""))
        source_is_index = not is_external_node(source_node) and (
            source_path == "index.md" or source_path.endswith("/index.md")
        )
        target_is_index = not is_external_node(target_node) and (
            target_path == "index.md" or target_path.endswith("/index.md")
        )
        external_reference = is_external_node(source_node) or is_external_node(target_node)
        index_link = not external_reference and (source_is_index or target_is_index)
        origins = {str(item) for item in visual_edge["origins"] if item}
        graph_edges.append(
            {
                "id": f"edge-{len(graph_edges)}",
                "source": source,
                "target": target,
                "relation": ", ".join(sorted(str(item) for item in visual_edge["relations"] if item)),
                "origin": ", ".join(sorted(origins)),
                "bidirectional": (source, target) in directions and (target, source) in directions,
                "bodyOnly": origins == {"markdown_body"},
                "externalReference": external_reference,
                "indexLink": index_link,
            }
        )

    graph_json = json.dumps(
        {"nodes": graph_nodes, "edges": graph_edges},
        ensure_ascii=True,
        sort_keys=True,
    ).replace("</", "<\\/")
    focus_options = []
    for graph_node in sorted(graph_nodes, key=lambda item: item["title"].lower()):
        selected = " selected" if graph_node["path"] == "index.md" else ""
        focus_options.append(
            '<option value="'
            + html.escape(graph_node["id"], quote=True)
            + '"'
            + selected
            + ">"
            + html.escape(graph_node["title"])
            + " / "
            + html.escape(graph_node["namespace"])
            + "</option>"
        )
    visual_script = r"""
<script>
  const graphData = __GRAPH_DATA__;
  const container = document.getElementById("knowledge-graph");
  const stage = document.getElementById("graph-stage");
  const tooltip = document.getElementById("graph-tooltip");
  const input = document.getElementById("graph-search");
  const resetButton = document.getElementById("reset-layout");
  const focusSelect = document.getElementById("focus-select");
  const focusRadius = document.getElementById("focus-radius");
  const focusRadiusStatus = document.getElementById("focus-radius-status");
  const clearFocusButton = document.getElementById("clear-focus");
  const openFocusButton = document.getElementById("open-focus");
  const graphStatus = document.getElementById("graph-status");
  const alertBox = document.getElementById("graph-alert");
  const nodes = graphData.nodes.map((node) => ({ ...node }));
  const topicNodes = nodes.filter((node) => !node.external);
  const externalNodes = nodes
    .filter((node) => node.external)
    .sort((left, right) => left.title.localeCompare(right.title));
  const namespaceOrder = [
    "maps",
    "model-elements",
    "frameworks",
    "applications",
    "concepts",
    "policy-classes",
    "problem-classes",
    "algorithms"
  ];
  const namespaceRank = new Map(namespaceOrder.map((namespace, index) => [namespace, index]));
  const namespaceGroups = Array.from(
    topicNodes.filter((node) => node.path !== "index.md").reduce((groups, node) => {
      if (!groups.has(node.namespace)) {
        groups.set(node.namespace, {
          id: `group:${node.namespace}`,
          label: node.namespace,
          namespace: node.namespace,
          color: node.color
        });
      }
      return groups;
    }, new Map()).values()
  ).sort(
    (left, right) =>
      (namespaceRank.get(left.namespace) ?? 999) - (namespaceRank.get(right.namespace) ?? 999) ||
      left.namespace.localeCompare(right.namespace)
  );
  const groupByNamespace = new Map(namespaceGroups.map((group) => [group.namespace, group]));
  const nodeById = new Map(nodes.map((node) => [node.id, node]));
  const links = graphData.edges.filter((edge) => nodeById.has(edge.source) && nodeById.has(edge.target));
  const indexNode = nodes.find((node) => node.path === "index.md") || nodes[0];
  function isRootIndexNode(node) {
    return node.path === "index.md";
  }
  function isGroupIndexNode(node) {
    return !node.external && node.path.endsWith("/index.md");
  }
  const adjacency = new Map(nodes.map((node) => [node.id, []]));
  links.forEach((edge) => {
    adjacency.get(edge.source).push({ id: edge.target, edge });
    adjacency.get(edge.target).push({ id: edge.source, edge });
  });

  if (!window.cytoscape) {
    alertBox.hidden = false;
    container.innerHTML = "";
    throw new Error("Cytoscape.js did not load");
  }

  const indexSearch = bfs(indexNode.id);
  const allRadiusValue = 5;

  const layoutName = "collision-spaced groups";
  const groupMembers = new Map(
    namespaceGroups.map((group) => [
      group.namespace,
      topicNodes
        .filter((node) => node.namespace === group.namespace && !isRootIndexNode(node) && !isGroupIndexNode(node))
        .sort((left, right) => {
          const leftDepth = indexSearch.dist.get(left.id) ?? Infinity;
          const rightDepth = indexSearch.dist.get(right.id) ?? Infinity;
          if (leftDepth !== rightDepth) return leftDepth - rightDepth;
          return left.title.localeCompare(right.title);
        })
    ])
  );
  const memberIndex = new Map();
  for (const members of groupMembers.values()) {
    members.forEach((node, index) => memberIndex.set(node.id, index));
  }
  const externalIndex = new Map(externalNodes.map((node, index) => [node.id, index]));

  function localRingSlots(count) {
    return Math.max(6, Math.ceil(Math.sqrt(Math.max(1, count))) * 3);
  }

  function groupRadius(count) {
    const rings = Math.max(1, Math.ceil(count / localRingSlots(count)));
    return 105 + rings * 72;
  }

  const groupRadii = new Map(
    namespaceGroups.map((group) => [
      group.namespace,
      groupRadius((groupMembers.get(group.namespace) || []).length)
    ])
  );
  const groupPadding = 96;
  const indexPadding = 210;
  const maxGroupRadius = Math.max(120, ...Array.from(groupRadii.values()));
  const packedCircumference = Array.from(groupRadii.values()).reduce(
    (sum, radius) => sum + radius * 2 + groupPadding,
    0
  );
  const groupCount = Math.max(1, namespaceGroups.length);
  const baseOrbitRadius = Math.max(
    maxGroupRadius + indexPadding,
    packedCircumference / (Math.PI * 2)
  );
  const namespaceAngles = new Map(
    namespaceGroups.map((group, index) => [
      group.namespace,
      -Math.PI / 2 + (Math.PI * 2 * index) / Math.max(1, namespaceGroups.length)
    ])
  );
  function initialGroupCenters() {
    return namespaceGroups.map((group) => {
      const angle = namespaceAngles.get(group.namespace) || 0;
      const groupRadiusValue = groupRadii.get(group.namespace) || maxGroupRadius;
      const orbitRadius = baseOrbitRadius + groupRadiusValue * 0.2;
      return {
        namespace: group.namespace,
        radius: groupRadiusValue,
        targetX: Math.cos(angle) * orbitRadius,
        targetY: Math.sin(angle) * orbitRadius,
        x: Math.cos(angle) * orbitRadius,
        y: Math.sin(angle) * orbitRadius
      };
    });
  }

  function separateGroupCenters() {
    const centers = initialGroupCenters();
    for (let iteration = 0; iteration < 180; iteration += 1) {
      centers.forEach((center) => {
        center.x += (center.targetX - center.x) * 0.018;
        center.y += (center.targetY - center.y) * 0.018;
      });

      for (let leftIndex = 0; leftIndex < centers.length; leftIndex += 1) {
        for (let rightIndex = leftIndex + 1; rightIndex < centers.length; rightIndex += 1) {
          const left = centers[leftIndex];
          const right = centers[rightIndex];
          let dx = right.x - left.x;
          let dy = right.y - left.y;
          let distance = Math.hypot(dx, dy);
          if (distance < 0.001) {
            const angle = namespaceAngles.get(right.namespace) || 0;
            dx = Math.cos(angle);
            dy = Math.sin(angle);
            distance = 1;
          }
          const minimumDistance = left.radius + right.radius + groupPadding;
          if (distance >= minimumDistance) continue;
          const push = (minimumDistance - distance) / 2;
          const nx = dx / distance;
          const ny = dy / distance;
          left.x -= nx * push;
          left.y -= ny * push;
          right.x += nx * push;
          right.y += ny * push;
        }
      }

      centers.forEach((center) => {
        let distance = Math.hypot(center.x, center.y);
        if (distance < 0.001) {
          const angle = namespaceAngles.get(center.namespace) || 0;
          center.x = Math.cos(angle);
          center.y = Math.sin(angle);
          distance = 1;
        }
        const minimumDistance = center.radius + indexPadding;
        if (distance < minimumDistance) {
          const scale = minimumDistance / distance;
          center.x *= scale;
          center.y *= scale;
        }
      });
    }

    return new Map(
      centers.map((center) => [
        center.namespace,
        {
          x: center.x,
          y: center.y
        }
      ])
    );
  }

  const groupCenters = separateGroupCenters();
  const groupOuterRadius = Math.max(
    baseOrbitRadius + maxGroupRadius,
    ...namespaceGroups.map((group) => {
      const center = groupCenters.get(group.namespace) || { x: 0, y: 0 };
      return Math.hypot(center.x, center.y) + (groupRadii.get(group.namespace) || maxGroupRadius);
    })
  );
  const externalOrbitRadius = groupOuterRadius + 190;

  function externalLayerPosition(node) {
    const count = Math.max(1, externalNodes.length);
    const slots = Math.max(18, Math.ceil(Math.sqrt(count)) * 6);
    const index = externalIndex.get(node.id) || 0;
    const ring = Math.floor(index / slots);
    const angle = -Math.PI / 2 + ((index % slots) / slots) * Math.PI * 2 + ring * 0.17;
    const radius = externalOrbitRadius + ring * 86;
    return {
      x: Math.cos(angle) * radius,
      y: Math.sin(angle) * radius
    };
  }

  function concentricPosition(node) {
    if (isRootIndexNode(node)) return { x: 0, y: 0 };
    if (node.external) return externalLayerPosition(node);

    const center = groupCenters.get(node.namespace) || { x: 0, y: 0 };
    if (isGroupIndexNode(node)) return { x: center.x, y: center.y };

    const members = groupMembers.get(node.namespace) || [node];
    const index = memberIndex.get(node.id) || 0;
    const depth = indexSearch.dist.get(node.id);
    const depthNudge = Number.isFinite(depth) ? Math.min(3, Math.max(1, depth)) * 8 : 0;
    const slots = localRingSlots(members.length);
    const localRing = Math.floor(index / slots);
    const localAngle = ((index % slots) / slots) * Math.PI * 2 + localRing * 0.31;
    const localRadius = 58 + localRing * 72 + depthNudge;

    return {
      x: center.x + Math.cos(localAngle) * localRadius,
      y: center.y + Math.sin(localAngle) * localRadius
    };
  }

  function layoutOptions({ fit = true, focused = false, animated = false } = {}) {
    return {
      name: "preset",
      fit,
      padding: focused ? 42 : 36,
      animate: animated ? "end" : false,
      animationDuration: animated ? 260 : 0,
      positions: (node) => {
        if (node.hasClass("article-node")) return concentricPosition(node.data());
        return node.position();
      }
    };
  }

  const cy = cytoscape({
    container,
    elements: [
      ...namespaceGroups.map((group) => ({
        group: "nodes",
        data: {
          id: group.id,
          label: group.label,
          namespace: group.namespace,
          color: group.color
        },
        classes: "group-node",
        grabbable: false,
        selectable: false
      })),
      ...nodes.map((node) => ({
        group: "nodes",
        data: {
          id: node.id,
          ...(node.external || isRootIndexNode(node) ? {} : { parent: groupByNamespace.get(node.namespace).id }),
          title: node.title,
          label: node.external ? node.icon : node.title,
          path: node.path,
          namespace: node.namespace,
          summary: node.summary,
          url: node.url,
          color: node.color,
          external: node.external,
          externalKind: node.externalKind
        },
        position: concentricPosition(node),
        locked: isRootIndexNode(node) || isGroupIndexNode(node) || node.external,
        classes: [
          "article-node",
          isGroupIndexNode(node) ? "group-index-node" : "",
          node.external ? "external-node" : "",
          node.externalKind ? `external-${node.externalKind}` : ""
        ].filter(Boolean).join(" ")
      })),
      ...links.map((edge) => ({
        group: "edges",
        data: {
          id: edge.id,
          source: edge.source,
          target: edge.target,
          relation: edge.relation,
          origin: edge.origin,
          label: edge.relation,
          bidirectional: edge.bidirectional,
          externalReference: edge.externalReference,
          indexLink: edge.indexLink
        },
        classes: [
          edge.bidirectional ? "bidirectional" : "",
          edge.externalReference ? "external-reference" : "",
          edge.indexLink ? "index-link" : ""
        ].filter(Boolean).join(" ")
      }))
    ],
    layout: layoutOptions({ fit: true, focused: false, animated: false }),
    minZoom: 0.15,
    maxZoom: 3.5,
    wheelSensitivity: 0.18,
    style: [
      {
        selector: "node.article-node",
        style: {
          "background-color": "data(color)",
          "border-color": "#fff",
          "border-width": 2,
          "color": "#202b36",
          "font-size": 11,
          "height": 22,
          "label": "data(label)",
          "overlay-opacity": 0,
          "text-background-color": "#ffffff",
          "text-background-opacity": 0.78,
          "text-background-padding": 2,
          "text-halign": "center",
          "text-margin-y": -9,
          "text-max-width": 110,
          "text-valign": "top",
          "text-wrap": "wrap",
          "width": 22
        }
      },
      {
        selector: "node.group-node",
        style: {
          "background-color": "data(color)",
          "background-opacity": 0.07,
          "border-color": "data(color)",
          "border-opacity": 0.42,
          "border-width": 2,
          "color": "data(color)",
          "font-size": 12,
          "font-weight": 700,
          "label": "data(label)",
          "overlay-opacity": 0,
          "padding": 24,
          "shape": "round-rectangle",
          "text-background-color": "#ffffff",
          "text-background-opacity": 0.72,
          "text-background-padding": 2,
          "text-halign": "center",
          "text-margin-y": -8,
          "text-valign": "top",
          "z-compound-depth": "bottom",
          "z-index": 0
        }
      },
      {
        selector: "node.external-node",
        style: {
          "background-color": "#f8fafc",
          "border-color": "#8b949e",
          "border-width": 2,
          "color": "#4b5563",
          "font-size": 12,
          "font-weight": 800,
          "height": 21,
          "shape": "ellipse",
          "text-background-opacity": 0,
          "text-halign": "center",
          "text-margin-y": 0,
          "text-max-width": 21,
          "text-valign": "center",
          "text-wrap": "none",
          "width": 21,
          "z-index": 8
        }
      },
      {
        selector: "node.external-wikipedia",
        style: { "border-color": "#6b7280", "color": "#111827" }
      },
      {
        selector: "node.external-torchrl",
        style: { "border-color": "#b45309", "color": "#7c2d12" }
      },
      {
        selector: "node.external-pytorch",
        style: { "border-color": "#b45309", "color": "#7c2d12" }
      },
      {
        selector: "node.external-scipy",
        style: { "border-color": "#2563eb", "color": "#1d4ed8" }
      },
      {
        selector: "node.external-gymnasium",
        style: { "border-color": "#16a34a", "color": "#166534" }
      },
      {
        selector: 'node.article-node[path = "index.md"]',
        style: { "height": 34, "width": 34, "border-color": "#111827", "border-width": 3 }
      },
      {
        selector: "node.group-index-node",
        style: {
          "height": 30,
          "width": 30,
          "border-color": "#111827",
          "border-width": 3,
          "font-size": 12,
          "font-weight": 700,
          "text-margin-y": -12,
          "z-index": 12
        }
      },
      {
        selector: "edge",
        style: {
          "curve-style": "bezier",
          "line-color": "#111827",
          "line-style": "solid",
          "source-arrow-color": "#111827",
          "source-arrow-shape": "none",
          "target-arrow-color": "#111827",
          "target-arrow-shape": "triangle",
          "width": 1.35
        }
      },
      {
        selector: "edge.index-link",
        style: {
          "line-color": "rgba(156, 163, 175, .5)",
          "line-style": "dotted",
          "source-arrow-color": "rgba(156, 163, 175, .45)",
          "target-arrow-color": "rgba(156, 163, 175, .45)",
          "width": 0.9
        }
      },
      {
        selector: "edge.external-reference",
        style: {
          "line-color": "#2563eb",
          "line-style": "dashed",
          "source-arrow-color": "#2563eb",
          "target-arrow-color": "#2563eb",
          "width": 1.15
        }
      },
      {
        selector: "edge.bidirectional",
        style: { "source-arrow-shape": "triangle" }
      },
      {
        selector: ".hidden",
        style: { "display": "none" }
      },
      {
        selector: ".path",
        style: {
          "border-color": "#111827",
          "border-width": 4,
          "line-color": "#111827",
          "source-arrow-color": "#111827",
          "target-arrow-color": "#111827",
          "width": 3.2,
          "z-index": 20
        }
      },
      {
        selector: "edge.index-link.path",
        style: {
          "line-color": "rgba(156, 163, 175, .72)",
          "line-style": "dotted",
          "source-arrow-color": "rgba(156, 163, 175, .68)",
          "target-arrow-color": "rgba(156, 163, 175, .68)",
          "width": 1.5
        }
      },
      {
        selector: "edge.external-reference.path",
        style: {
          "line-color": "#2563eb",
          "line-style": "dashed",
          "source-arrow-color": "#2563eb",
          "target-arrow-color": "#2563eb",
          "width": 2.2
        }
      },
      {
        selector: ".focus",
        style: { "border-color": "#7a4e18", "border-width": 4, "height": 36, "width": 36, "z-index": 30 }
      },
      {
        selector: ".neighbor",
        style: { "border-color": "#256f6c", "border-width": 3, "z-index": 18 }
      }
    ]
  });

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function bfs(startId) {
    const dist = new Map(nodes.map((node) => [node.id, Infinity]));
    const parent = new Map();
    const parentEdge = new Map();
    const queue = [startId];
    dist.set(startId, 0);
    for (let index = 0; index < queue.length; index += 1) {
      const current = queue[index];
      for (const next of adjacency.get(current) || []) {
        if (!Number.isFinite(dist.get(next.id))) {
          dist.set(next.id, dist.get(current) + 1);
          parent.set(next.id, current);
          parentEdge.set(next.id, next.edge.id);
          queue.push(next.id);
        }
      }
    }
    return { dist, parent, parentEdge };
  }

  function shortestPath(startId, targetId) {
    const search = bfs(startId);
    if (!Number.isFinite(search.dist.get(targetId))) return { nodes: [], edges: [] };
    const pathNodes = [];
    const pathEdges = [];
    let current = targetId;
    while (current) {
      pathNodes.push(current);
      const edgeId = search.parentEdge.get(current);
      if (edgeId) pathEdges.push(edgeId);
      if (current === startId) break;
      current = search.parent.get(current);
    }
    return { nodes: pathNodes.reverse(), edges: pathEdges.reverse() };
  }

  function matchingIds(query) {
    if (!query) return null;
    const matched = new Set();
    const neighborContext = new Set();
    nodes.forEach((node) => {
      const text = `${node.title} ${node.namespace} ${node.path} ${node.summary}`.toLowerCase();
      if (text.includes(query)) matched.add(node.id);
    });
    matched.forEach((id) => {
      for (const next of adjacency.get(id) || []) neighborContext.add(next.id);
    });
    return { matched, neighborContext };
  }

  function visibleIds(focusPath) {
    const query = input.value.toLowerCase().trim();
    const search = matchingIds(query);
    const focusId = focusSelect.value;
    const ids = new Set();
    if (focusId) {
      const radius = Number(focusRadius.value);
      if (radius >= allRadiusValue) {
        nodes.forEach((node) => ids.add(node.id));
      } else {
        const focusSearch = bfs(focusId);
        nodes.forEach((node) => {
          if (focusSearch.dist.get(node.id) <= radius || focusPath.nodes.includes(node.id)) ids.add(node.id);
        });
      }
    } else {
      nodes.forEach((node) => ids.add(node.id));
    }
    if (!search) return ids;
    return new Set(
      Array.from(ids).filter(
        (id) => search.matched.has(id) || search.neighborContext.has(id) || focusPath.nodes.includes(id)
      )
    );
  }

  let layoutTimer = null;
  function queueLayout() {
    window.clearTimeout(layoutTimer);
    layoutTimer = window.setTimeout(() => {
      const visible = cy.elements().not(".hidden");
      if (!visible.nodes().length) return;
      visible.layout(layoutOptions({ fit: true, focused: Boolean(focusSelect.value), animated: true })).run();
    }, 30);
  }

  function updateStatus(focusPath) {
    const focusId = focusSelect.value;
    const visibleCount = cy.nodes(".article-node").not(".hidden").length;
    const visibleExternalCount = cy.nodes(".external-node").not(".hidden").length;
    const visibleTopicCount = visibleCount - visibleExternalCount;
    if (!focusId) {
      graphStatus.textContent =
        `${visibleTopicCount} topics + ${visibleExternalCount} external references` +
        ` · index centered · ${layoutName}`;
      openFocusButton.disabled = false;
      return;
    }

    const focusNode = nodeById.get(focusId);
    const depth = indexSearch.dist.get(focusId);
    const indexDistance = Number.isFinite(depth) ? `${depth} hops from index` : "unlinked";
    graphStatus.textContent =
      `${focusNode.title} · ${focusNode.namespace} · ${visibleTopicCount} topics` +
      ` + ${visibleExternalCount} external references · ${indexDistance} · ${layoutName}`;
    openFocusButton.disabled = false;
  }

  function updateGraph(shouldLayout = true) {
    const focusId = focusSelect.value;
    const focusPath = focusId ? shortestPath(indexNode.id, focusId) : { nodes: [indexNode.id], edges: [] };
    const shown = visibleIds(focusPath);
    const focusNeighborIds = new Set();
    if (focusId) {
      for (const next of adjacency.get(focusId) || []) focusNeighborIds.add(next.id);
    }

    cy.batch(() => {
      cy.elements().removeClass("hidden path focus neighbor");
      cy.nodes(".article-node").forEach((node) => {
        if (!shown.has(node.id())) node.addClass("hidden");
      });
      cy.nodes(".group-node").forEach((group) => {
        const namespace = group.data("namespace");
        const hasVisibleChild = nodes.some(
          (node) => !node.external && node.namespace === namespace && shown.has(node.id)
        );
        if (!hasVisibleChild) group.addClass("hidden");
      });
      cy.edges().forEach((edge) => {
        const sourceShown = shown.has(edge.source().id());
        const targetShown = shown.has(edge.target().id());
        if (!sourceShown || !targetShown) edge.addClass("hidden");
      });
      focusPath.nodes.forEach((id) => cy.getElementById(id).addClass("path"));
      focusPath.edges.forEach((id) => cy.getElementById(id).addClass("path"));
      if (focusId) cy.getElementById(focusId).addClass("focus");
      focusNeighborIds.forEach((id) => cy.getElementById(id).addClass("neighbor"));
    });

    const radius = Number(focusRadius.value);
    focusRadiusStatus.textContent = radius >= allRadiusValue ? "ALL" : String(radius);
    clearFocusButton.disabled = focusId === indexNode.id;
    updateStatus(focusPath);
    if (shouldLayout) queueLayout();
  }

  function selectFocus(nodeId) {
    focusSelect.value = nodeId;
    updateGraph(true);
  }

  cy.on("tap", "node.group-node", (event) => {
    event.stopPropagation();
  });
  cy.on("tap", "node.article-node", (event) => {
    selectFocus(event.target.id());
  });
  cy.on("dbltap", "node.article-node", (event) => {
    window.location.href = event.target.data("url");
  });
  cy.on("mouseover", "node.article-node", (event) => {
    const node = event.target;
    const data = node.data();
    node.addClass("focus");
    tooltip.innerHTML =
      `<strong>${escapeHtml(data.title)}</strong><br>` +
      `${escapeHtml(data.namespace)} / ${escapeHtml(data.path)}<br>${escapeHtml(data.summary)}`;
    tooltip.style.opacity = "1";
  });
  cy.on("mousemove", "node.article-node", (event) => {
    const rendered = event.renderedPosition;
    tooltip.style.left = `${rendered.x + 12}px`;
    tooltip.style.top = `${rendered.y + 12}px`;
  });
  cy.on("mouseout", "node.article-node", (event) => {
    if (event.target.id() !== focusSelect.value) event.target.removeClass("focus");
    tooltip.style.opacity = "0";
  });

  input.addEventListener("input", () => updateGraph(false));
  focusRadius.addEventListener("input", () => updateGraph(true));
  focusSelect.addEventListener("change", () => updateGraph(true));
  clearFocusButton.addEventListener("click", () => {
    focusSelect.value = indexNode.id;
    updateGraph(true);
  });
  openFocusButton.addEventListener("click", () => {
    const node = nodeById.get(focusSelect.value || indexNode.id);
    if (node) window.location.href = node.url;
  });
  resetButton.addEventListener("click", () => {
    cy.fit(cy.elements().not(".hidden"), 36);
  });
  window.addEventListener("resize", () => {
    cy.resize();
    queueLayout();
  });

  updateGraph(true);
</script>
""".replace("__GRAPH_DATA__", graph_json)

    body = f"""
<section class="graph-page">
  <div class="graph-filter">
    <input id="graph-search" class="search" type="search" placeholder="Search title, namespace, path, or summary...">
    <select id="focus-select" aria-label="Focus topic">{"".join(focus_options)}</select>
    <label class="range-control" for="focus-radius">
      Radius
      <input id="focus-radius" type="range" min="1" max="5" step="1" value="1">
      <span id="focus-radius-status"></span>
    </label>
    <button id="clear-focus" type="button">Index</button>
    <button id="open-focus" type="button">Open</button>
    <button id="reset-layout" type="button">Fit</button>
    <span id="graph-status" class="graph-status">{len(graph_nodes)} nodes · {len(graph_edges)} edges</span>
  </div>
  <div id="graph-stage" class="graph-stage graph-stage-full">
    <div id="graph-alert" class="graph-alert" hidden>
      Cytoscape.js did not load. The generated node and edge tables are still available below.
    </div>
    <div id="knowledge-graph" class="knowledge-graph" role="img"
         aria-label="Node and line graph of sequential decision analytics articles"></div>
    <div id="graph-tooltip" class="graph-tooltip"></div>
  </div>
</section>
<script src="https://unpkg.com/cytoscape/dist/cytoscape.min.js"></script>
{visual_script}
"""
    current_page.write_text(
        render_shell("Graph View", current_page, nodes, body, main_class="graph-main"),
        encoding="utf-8",
    )


def main() -> int:
    if not CORPUS_ROOT.exists():
        raise FileNotFoundError(f"Corpus root does not exist: {CORPUS_ROOT}")
    nodes, edges = load_graph()
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)
    render_markdown_pages(nodes, edges)
    render_index(nodes, edges)
    render_graph(nodes, edges)
    print(f"Rendered {len(nodes)} nodes and {len(edges)} edges to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
