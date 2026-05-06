# Inventory Lab Phase Plan

## Current Phase

**Current Phase:** Not designated

**Status:** Waiting for human approval

**Next Phase:** Not designated; waiting for human approval.

`PLAN.md` is intentionally limited to active or forward-looking work. Historical
phase records should live in commits, PRs, release notes, and durable contract
docs rather than in this phase marker.

## Purpose

`PLAN.md` is the compact phase marker and roadmap that agents can load on every
task. Detailed contracts, rationale, historical phase records, and reusable
workflow guidance belong in the referenced docs, not here.

## Required References

Read only the references relevant to the task after this file and
`docs/agent_governance.md`:

- `docs/math_appendix.md` - formal simulator MDP and tensor contract
- `docs/training_rules.md` - training boundaries and GPU rollout rules
- `docs/agents.md` - agent model-routing, optional NIM, NAT boundaries, and
  audit expectations
- `docs/algorithmic-discovery/discovery-subsystem.md` - discovery subsystem
  contract, candidate APIs, evaluator artifacts, seed policy, TS1/TS2 targets,
  and promotion rules
- `docs/researcher_ui_contract.md` - researcher UI personas, artifact inventory,
  surface map, seed redaction, audit schemas, and architecture decision
- `docs/future-work.md` - deferred validation, modeling, performance, policy
  tuning, observation, and regularization follow-ups
- `docs/overhead-analysis.md` - TS2 memory diagnostic and minibatch-generator
  fix notes
- `src/inventory_lab/config/discovery.py` - discovery config Pydantic anchor
  consumed by future UI config preview and validation surfaces
- `configs/discovery/seeds/` - named search, validation, and hidden promotion
  seed bundles used by UI redaction and split labeling
- `scripts/check_discovery_docs.py` - discovery documentation guardrail

## Live Guardrails

- The simulator remains the source of truth for state transitions, stochastic
  processes, feasibility, costs, rewards, and KPIs.
- UI, dashboard, and agent layers consume simulator and evaluator artifacts;
  they do not define ranking semantics or MDP behavior.
- Search, validation, and held-out promotion evidence must remain visually and
  programmatically separated so hidden promotion seeds or stress scenarios do
  not leak into future candidate context.
- Every chart, recommendation, and action must trace back to explicit configs,
  manifests, score artifacts, candidate records, seed split labels, hardware,
  code hashes, commands, and artifact paths.
- Launch and agent actions must be auditable records with input artifact IDs,
  model/profile when applicable, permissions, proposed command or config diff,
  expected outputs, status, and timestamps.
- Future UI work must preserve the documented validation tiers, scaled-network
  coverage expectations for TS1/TS2 wiring changes, and GPU hot-path discipline.
- TS1 readiness limitations remain tracked in `docs/future-work.md`. Keep those
  limitations visible in evaluator output, UI summaries, and promotion artifacts
  until the baseline calibration and candidate-visible observation questions are
  explicitly closed or accepted by human review.
