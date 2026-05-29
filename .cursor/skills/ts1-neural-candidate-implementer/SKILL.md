---
name: ts1-neural-candidate-implementer
description: Implement TS1 centralized_mlp, decentralized_mlp, or gnn_policy discovery candidates without downgrading them to smoke/action_scale_probe templates. Use when writing Deep Agents or human-authored candidate-local policy code for a selected neural TS1 idea.
---

# TS1 Neural Candidate Implementer

## Purpose

Build candidate-local neural policy code that preserves the selected TS1 policy
representation from task packet to metadata to source. This skill is for
`centralized_mlp`, `decentralized_mlp`, and `gnn_policy` candidates only.
Use the smoke workflow instead for `action_scale_probe`.

## Read First

Always read:

- `docs/agent_governance.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md`
- the selected `task_packet.json`
- `candidate_metadata_template.json`
- `prompt.md`

The task packet and metadata template are the source of truth for
representation, action format, implementation mechanism, allowed imports,
mutation scope, device, budgets, idea IDs, selector decision, and artifact
output directory.

## Non-Negotiable Contract

Do not change these fields from `candidate_metadata_template.json`:

- `family`
- `representation`
- `policy_search_representation`
- `implementation_mechanism`
- `action_format`
- `allowed_imports`
- `mutation_scope`
- `device`
- `budgets`
- `task_packet_id`
- `idea_ids`
- `selector_decision_id`
- `artifact_output_dir`

If the selected idea is neural but the template says `action_scale_probe`, stop.
That is a discovery-config or task-packet mismatch, not an implementation task.

## Required Source Shape

Write only candidate-local outputs allowed by the candidate-harness manifest.

`candidate.py` must define:

- literal `CANDIDATE_METADATA`
- `class CandidatePolicy`
- `reset(self, *, batch_size, device)`
- `act(self, observation, context) -> torch.Tensor`

For neural TS1 candidates:

- `CANDIDATE_METADATA["uses_observation"]` must be `True`
- `CANDIDATE_METADATA["action_decoder"]` must name evaluator-owned decoding
- `CANDIDATE_METADATA["feature_contract"]` must match the representation
- `act()` must use observation values, not only shape/device/dtype
- `act()` returns finite raw logits/features when `action_format` is
  `raw_representation`; raw outputs may be negative before evaluator decoding

## Representation Checks

For `centralized_mlp`:

- Use the global observation tensor as input.
- Define or instantiate a `torch.nn.Module`.
- Emit raw shape `(B, |F|)`.
- Feature contract uses `observation_scope: global`.

For `decentralized_mlp`:

- Use local or role-scoped features derived from the candidate-visible
  observation.
- Assemble one joint action tensor with shape `(B, |F|)`.
- Feature contract declares `observation_scope: local` or `role_scoped` and
  lists `local_features`.

For `gnn_policy`:

- Use graph/topology features available in candidate-visible context or encoded
  observation features.
- Define message-passing behavior with a `torch.nn.Module`.
- Emit either flat raw logits `(B, |F|)` or dense logits `(B, E, K)` if the
  evaluator/graph contract supports gathering.
- Feature contract declares `graph_features` and `message_passing: true`.

## Hot-Path Rules

Inside `act()` never use:

- `.cpu()`
- `.numpy()`
- `.item()`
- `tolist()`
- tensor truthiness or tensor-to-Python conversion
- per-environment Python loops
- filesystem, network, subprocess, or agent calls

Keep any Python control flow batch-level and shape-static.

## Stop Conditions

Stop rather than writing code if:

- selected idea tag and task-packet representation disagree
- neural representation is not allowed by the discovery config
- the template uses a smoke implementation mechanism for a neural idea
- the task packet requires simulator, evaluator, cost, reward, KPI, demand,
  lead-time, graph, seed, or promotion changes
- required observation or graph features are not candidate-visible
