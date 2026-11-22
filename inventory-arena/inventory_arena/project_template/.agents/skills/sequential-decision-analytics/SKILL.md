---
name: sequential-decision-analytics
description: Research and navigate academic concepts in the bundled sequential-decision Markdown graph. Use for model formulation, uncertainty, inventory-control concepts, policy classes, reinforcement learning, approximate dynamic programming, stochastic search, and related method discovery. Use the project's domain development guidance for implementing, training, validating, or evaluating candidates.
---

# Sequential Decision Analytics

## Purpose

Use this skill to navigate the repo-local Markdown graph for sequential
decisions under uncertainty, with an application focus on supply-chain
replenishment policy engines.

Skill-relative corpus path: `references/sequential-decision-analytics/`. Resolve
this skill's installed directory rather than assuming a repository-relative
location.

The corpus is a graph, not a linear textbook. Its root `index.md` is the
required routing page for orienting any traversal; topic pages are compact
implementation references.

The canonical framing source for this corpus is Warren B. Powell,
`Reinforcement Learning and Stochastic Optimization: A Unified Framework for Sequential Decisions`
(2022). Use Powell as the terminology anchor for:

- the five modeling elements: state, decision, exogenous information,
  transition, and objective;
- the four universal policy classes: policy function approximations, cost
  function approximations, value function approximations, and direct lookahead
  policies;
- the distinction between model formulation and policy design;
- reinforcement learning as one method community inside the broader graph.

Do not copy textbook prose into the knowledgebase. Paraphrase and translate
ideas into implementation guidance for agents building policies in this repo.

## Routing

Start with `index.md` unless the user explicitly names a specific page. It is
the canonical entry point for the corpus and keeps method choices grounded in
the graph's model-first structure. Then default to the model-first route unless
the user already has a precise method question:

1. Read `index.md`.
2. Read the relevant application node.
3. Identify state, decision, exogenous information, transition, objective, and
   policy.
4. Compare policy families.
5. Choose candidate algorithms or training systems.

Do not treat reinforcement learning as the default root.

After `index.md`, use these entry points:

- `index.md` for the overview and topic indexes.
- `frameworks/index.md` for model-first and universal modeling perspectives.
- `model-elements/index.md` for state, decision, information, transition,
  objective, policy, and belief primitives.
- `applications/index.md` for inventory control and transfer examples.
- `policy-classes/index.md` for policy design families and hybrids.
- `problem-classes/index.md` for RL, stochastic search, stochastic programming,
  robust optimization, bandits, MDPs, and multiagent systems.
- `algorithms/index.md` for concrete learning and optimization algorithms.
- `concepts/index.md` for uncertainty, simulation, sampled models, online
  learning, neural networks, loss functions, and knowledge gradient.

Task-specific routes:

- Supply-chain policy design: `applications/index.md` ->
  `model-elements/index.md` -> `policy-classes/index.md`. Prefer simple
  replenishment baselines and stochastic search before expensive learned
  policies unless learning is explicitly requested.
- Model formulation: `frameworks/index.md` -> `model-elements/index.md`, then
  choose algorithms.
- Method discovery: `policy-classes/index.md` first, then
  `problem-classes/index.md` and `algorithms/index.md`.
- Uncertainty and evaluation: `concepts/index.md`.

## Search And Read

Use `rg` before opening many files:

```bash
SKILL_DIR=/resolved/path/to/sequential-decision-analytics
KB="$SKILL_DIR/references/sequential-decision-analytics"
rg -n "^# |^## Summary|^## Related Concepts" "$KB"
rg -n "inventory-control|Inventory Control|inventory|replenishment|policy|uncertainty|lead time" "$KB"
rg -n "^(part_of|depends_on|prerequisite_for|related_to|topic_index|topic_page):|\\[\\[" "$KB"
```

For corpus answers:

1. Search by title, summary terms, and domain vocabulary.
2. Inspect relationship frontmatter or the compiled graph only when edge
   traversal matters.
3. Read only the relevant sections: `Summary`, `Key Ideas`, `What It Is`,
   `How To Implement`, `Pros`, `Cons`, `Supply Chain Policy Discovery Use`,
   `Common Misconceptions`, and `Related Concepts`.
4. Convert promising concepts into policy hypotheses, implementation sketches,
   expected failure modes, and proposed small simulation tests. Distinguish
   conceptual expectations from measured experiment evidence.

## Development Handoff

Use the project's domain development guidance when a hypothesis moves into
implementation, training, or evaluation. For Inventory Lab projects, use
`inventory-policy-development` when installed. Use `python-development` for
Python refactors. Pass on
the model elements, candidate policy family, assumptions, and comparison plan.
Follow the session's ownership boundary: managers delegate through Arena;
developers use the requested local or cluster context. A readability-only
refactor does not require a new policy hypothesis or another corpus traversal.

## Knowledgebase Maintenance

Read `references/html-and-graph.md` only when asked to edit the corpus, refresh
the graph or HTML, expose a human-browsable view, or configure Obsidian access.

This corpus is a starting knowledgebase, not a substitute for current literature
search. If the user asks for novel or latest methods, combine this skill with
external research when available.
