# Experiment Parent Description Plan

## Goal

Let each child experiment explain why it was derived from its parent. Preserve
the existing lineage graph while making the tested direction inspectable: model
capacity changes, architecture changes such as a GNN, training-algorithm
changes, focused hypothesis tests, or larger strategic pivots.

The description belongs to the parent-child relationship. It explains the
change from the parent and why that change was worth testing; it is not a
general description of either experiment.

## Data Model

Add an optional `parent_description` string beside `parent_id` on `Experiment`.
The child record owns both fields because each experiment currently has at most
one parent.

Keep the representation flat for now:

```python
parent_id: str | None
parent_description: str | None
```

Do not introduce a general graph-edge model until experiments can have multiple
parents or other relationship types.

Enforce these invariants at the experiment-service boundary:

- a description is valid only when `parent_id` is present
- trim surrounding whitespace and reject an empty description
- preserve useful Markdown/plain-text content without imposing categories
- continue verifying that the referenced parent experiment exists

The description remains optional so existing roots and child records are
valid. The manager guidance should strongly encourage it for new child
experiments.

## Manager Workflow

### Creation

Extend `create_experiment` and `ExperimentService.create()` with
`parent_description`. Its tool description should ask for two concise pieces of
information:

1. what materially changes from the parent
2. why evidence from the parent motivates this test

Good descriptions are specific, for example:

> Replace the parent's MLP with a GNN to test whether explicit network topology
> improves coordination across echelons.

Avoid generic text such as "try another approach" or restating the child name.
Root experiments omit both parent fields.

### Refinement

Add a focused service operation and manager tool for updating only the parent
description. This lets the manager improve the rationale while planning or
after research clarifies the hypothesis without enabling general record
mutation or re-parenting.

Allow refinement until the experiment is terminal. Preserve parent identity;
changing lineage should require a separately designed operation. Updating the
description must update `updated_at`, persist through the experiment registry,
and publish an experiment-changed event so API and Dashboard consumers refresh.

## API and Dashboard

The existing typed experiment list and detail responses will expose
`parent_description` through their experiment models; no separate endpoint is
needed.

Make the rationale easy to inspect without overcrowding the lineage graph:

- show a short, escaped preview for a child when its lineage node is selected
  or focused
- show the complete description in the experiment detail drawer beside the
  linked parent
- label it with user-facing language such as **Why this branch** rather than
  the storage field name
- use an explicit empty state such as "No rationale recorded" for older child
  experiments
- do not show a rationale section for root experiments

Keep the full text out of graph node dimensions and edge labels; arbitrary text
there would make the family tree difficult to scan. The child detail view is
the authoritative inspection surface.

## Implementation Steps

### 1. Extend experiment persistence

- Add `parent_description` to `Experiment` with model validation for the paired
  parent fields.
- Extend `ExperimentService.create()` to validate, normalize, and persist it in
  the same registry write as `parent_id`.
- Add the focused description-update service method and event publication.
- Keep existing records readable through the optional default; do not add a
  registry migration.

### 2. Extend the manager tools and guidance

- Add `parent_description` to `CreateExperimentArgs` and the create tool.
- Add a typed tool for refining the description of an existing child.
- Update experiment middleware guidance to require a concrete rationale when a
  parent is selected and to preserve the parent's evaluation context.
- Return clear errors for a description on a root, a missing parent, blank
  text, or an attempted update to a terminal experiment.

### 3. Expose the rationale in the Dashboard

- Read the new field from existing experiment list/detail responses.
- Add the selected-child preview to the lineage interaction.
- Add the full **Why this branch** section and parent identity to the detail
  drawer.
- Preserve HTML escaping and keyboard-accessible selection/focus behavior.
- Refresh through the existing experiment SSE reload path.

### 4. Update documentation and fixtures

- Document the field and manager workflow in
  `docs/agent/experiment-process.md`.
- Update lineage examples to show concrete hypothesis-driven descriptions.
- Add descriptions to representative Dashboard fixture branches, including a
  small model change, an architecture change, a training change, and a strong
  pivot.
- Leave at least one older child without a description to exercise the empty
  state.

### 5. Test the behavior

- Model/service tests for valid roots, valid described children, invalid field
  combinations, whitespace normalization, missing parents, and persistence.
- Service tests for refinement, timestamp changes, terminal-state rejection,
  and event publication.
- Middleware tests for create/update tool schemas and rationale guidance.
- API tests proving list and detail responses include the field.
- Dashboard checks for preview, full detail, empty state, escaping, and roots.

## Non-Goals

- Multiple parents, merges, or crossover lineage.
- Typed change categories or controlled taxonomies.
- Automatic rationale generation from diffs, plans, reports, or metrics.
- Re-parenting an existing experiment.
- Moving rationale into plan or report files instead of durable experiment
  state.
- Changing simulator, policy, training, or evaluation semantics.

## Validation

Run from the repository root:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest \
  tests/test_experiment_service.py \
  tests/test_experiment_middleware.py \
  tests/test_api_service.py -q
git diff --check
```

Run the full agent test suite after focused checks pass.

## Completion Checklist

- [ ] A child can persist a concise explanation of its change and motivation.
- [ ] Parent identity and description are validated and written atomically.
- [ ] The manager captures the rationale at creation and can refine it later.
- [ ] Roots and existing child records remain valid without descriptions.
- [ ] API consumers receive the description through typed experiment models.
- [ ] Lineage selection previews the rationale without enlarging graph nodes.
- [ ] Experiment details show the complete **Why this branch** text.
- [ ] Focused and full agent validation passes.
