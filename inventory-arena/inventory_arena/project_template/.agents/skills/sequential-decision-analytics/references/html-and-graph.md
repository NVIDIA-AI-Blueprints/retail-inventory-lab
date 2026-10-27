# HTML And Graph Maintenance

Use this reference when maintaining the compiled JSONL graph or generated static
HTML browser for the sequential decision analytics corpus.

## Editing Rules

Use flat relationship properties with Obsidian wikilinks for typed graph edges:

```yaml
---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[model-elements/state-variable|State Variable]]"
---
```

Do not add nested `relationships:` lists. Local Markdown body links compile as
weaker `body_link` graph edges.

## Source And Output Paths

The compiler and renderer resolve these resources relative to their own files:

- source corpus: `references/sequential-decision-analytics/`
- compiled graph: `references/sequential-decision-analytics.graph.jsonl`
- output site: `references/sequential-decision-analytics-html/`

## Refresh Commands

Refresh the compiled graph first when Markdown frontmatter relationships or body
links changed:

```bash
python3 /resolved/path/to/sequential-decision-analytics/scripts/compile_decision_graph.py
```

Then regenerate the static HTML representation:

```bash
python3 /resolved/path/to/sequential-decision-analytics/scripts/render_decision_graph_html.py
```

Generated HTML is intentionally not stored with the skill. Open
`references/sequential-decision-analytics-html/graph.html` for the
interactive article graph and
`references/sequential-decision-analytics-html/index.html` for article browsing.

## Graph Semantics

The compiled graph and graph view use flat relationship frontmatter properties
as semantic edges and local Markdown body links as weaker graph context edges.
Index-routing edges render light and dotted; internal topic links and references
render black and solid; external reference edges render blue and dashed.

Wikipedia, official TorchRL, PyTorch, SciPy, and Gymnasium links in article
bodies compile as generic external reference nodes. Other external body links
remain clickable inside article pages but are not graph nodes or graph edges.

The graph page renders article nodes, relationship lines, namespace colors,
namespace/color compound groups, topic focus, shortest-path trails from
`index.md`, hover details, and click-through links to generated article pages.
Reciprocal visual edges are collapsed into one bidirectional edge. The graph
seeds `index.md` as a locked center focal node, spaces namespace/color compound
groups around that center, places each namespace's `index.md` node at the center
of its group, and arranges remaining articles in local concentric rings.

## Browser Notes

The graph view loads Cytoscape.js from a browser CDN. If the browser is offline,
use the generated index and article pages as the fallback navigation surface.

Generated HTML pages are useful as a public human-browsing artifact. They are
not the preferred context source for an LLM agent; for research work, load the
Markdown corpus and compiled JSONL graph instead.

## User Browsing and Obsidian

When the user wants to browse the knowledgebase or asks for a visual view,
generate the HTML first, then offer the generated `index.html` and `graph.html`
paths described above.

When the user asks to use Obsidian, do not create a root `.obsidian` folder to
redirect the vault. Obsidian does not support remapping a vault root that way.
Make or reuse a repository-root `knowledgebase` symlink to this skill's resolved
corpus directory. For the normal project installation, use:

```bash
ln -s .agents/skills/sequential-decision-analytics/references/sequential-decision-analytics knowledgebase
```
