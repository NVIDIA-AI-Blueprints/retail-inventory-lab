# Plan: OpenCode Candidate Harness as Narrow NAT Functions

## Current Phase

**Current Phase: Phase 2 - Controlled workspace and OpenCode harness [ ]**

For this OpenCode/NAT candidate harness roadmap, `PLAN.md` is the canonical
current-phase source.

Phase 1 is complete. Phase 2 is the next implementation phase. This
2026-05-20 docs-only alignment does not start Phase 2 implementation; code
changes for the harness still require explicit human approval.

Status convention:

- `[ ]` Not started
- `[~]` In progress
- `[x]` Complete

When completing a phase:

1. Mark the phase `[x]`.
2. Add a short completion note.
3. Move **Current Phase** to the next incomplete phase.
4. Record validation commands and known gaps.

## Objective

Implement an automated candidate-code harness using **OpenCode** for
candidate-local implementation and repair. NAT orchestrates the workflow through
narrow registered functions; OpenCode performs coding only inside a controlled
candidate workspace; the repo harness validates outputs and runs tests.

The evaluator remains the only authority for simulator rollout, baseline
comparison, scoring, and promotion evidence. Final promotion remains
human-gated.

Reference anchors for this roadmap include `src/inventory_lab/config/discovery.py`,
`configs/discovery/seeds/`, and `scripts/check_discovery_docs.py`.

## Plan Review - 2026-05-20

High-priority changes identified and applied:

- The Current Phase marker was stale because it pointed at completed Phase 1
  while the phase-completion rules require moving the marker to the next
  incomplete phase. The marker now points at Phase 2 without marking it in
  progress.
- Candidate coding and agent-authored code-review profiles must use the exact
  model identifier `openai/openai/gpt-5.5`. The plan and supporting docs now
  require the same identifier for both `coding_agent_profile` and
  `review_agent_profile`.

Medium-priority changes identified and applied:

- Supporting architecture docs must describe the repo-owned OpenCode harness
  rather than an unconstrained external coding agent.
- Supporting docs must include the completed Phase 1 artifact contracts and the
  upcoming `discover-implement-candidate` / `implement_candidate.yaml`
  integration path so they match the roadmap.

## Coding Model

OpenCode candidate implementation and agent-authored code-review material must
be configured to use the exact model identifier `openai/openai/gpt-5.5`:

```yaml
coding_agent_profile: openai/openai/gpt-5.5
review_agent_profile: openai/openai/gpt-5.5
```

Do not substitute aliases, provider-shortened names, or fallback models without
a future human-approved model-routing update. Manifests, run records, NAT
traces, and review records must preserve the exact configured string.

## Architecture

```mermaid
flowchart LR
  natPlan["NAT plan_candidates"] --> taskPacket["CodingTaskPacket"]
  taskPacket --> natImplement["NAT implement_candidate"]
  natImplement --> jobManifest["OpenCode job manifest"]
  jobManifest --> harness["Repo OpenCode harness"]
  harness --> workspace["Controlled candidate workspace"]
  workspace --> candidate["candidate.py and metadata"]
  candidate --> review["discover-review"]
  review --> evaluator["discover-evaluate"]
  evaluator --> score["score and candidate_record"]
  score --> laterNat["NAT analyze or promote later"]
```

NAT is the orchestration boundary. It may read redacted artifacts, write job
manifests, record traces, and record harness results through registered
functions. It must not execute arbitrary shell commands or synthesize native
fallback outputs when live NAT execution is unavailable.

OpenCode is the coding boundary. It may edit candidate-local files inside the
controlled workspace only. It must not edit simulator, evaluator, graph/config,
demand, lead-time, supplier, rollout, cost, reward, KPI, seed, or promotion
logic.

The repo harness is the validation boundary. It prepares the workspace, invokes
OpenCode with a fixed config/env-driven command, collects and validates outputs,
then invokes existing review and evaluator paths.

## Non-Negotiable Constraints

- Simulator semantics remain the source of truth.
- Candidate-facing changes must preserve the MDP declaration rules in
  `docs/agent_governance.md` and
  `docs/algorithmic-discovery/discovery-subsystem.md`.
- Hidden promotion seeds and hidden stress scenarios must never enter OpenCode
  prompts, job manifests, traces, logs, candidate files, or candidate-visible
  paths.
- OpenCode must run with a controlled working directory, constrained
  environment, explicit timeout, and explicit output allowlist.
- Coding and code-review agent profiles must resolve to the exact
  `openai/openai/gpt-5.5` model identifier and be recorded in artifacts.
- The harness must fail closed on missing NAT, missing OpenCode, missing
  artifacts, invalid traces, failed redaction, invalid candidate metadata,
  forbidden imports, hidden seed leaks, path traversal, symlinks, or edits
  outside the candidate workspace.
- Live OpenCode/NAT failures are integration gaps, not permission to fall back
  to heuristic candidate generation.
- Final promotion remains human-gated and based on evaluator artifacts only.

## Phases

### [x] Phase 0 - Plan and docs alignment

Write the roadmap into `PLAN.md` and align the documentation around the
OpenCode/NAT boundary before implementation begins.

Planned work:

- Document that `PLAN.md` is the current phase source for this harness.
- Update `docs/agents.md` to describe OpenCode as the coding agent profile used
  through a repo-owned harness, not as a simulator or evaluator authority.
- Update `docs/algorithmic-discovery/discovery-subsystem.md` with the candidate
  workspace and artifact handoff contract.
- Record that `openai/openai/gpt-5.5` is the exact `coding_agent_profile` and
  `review_agent_profile`.

Completion note:

- Completed on 2026-05-13. `PLAN.md` is the current-phase source for the
  OpenCode/NAT candidate harness; `docs/agents.md` documents OpenCode as the
  repo-harness coding boundary using `coding_agent_profile:
  openai/openai/gpt-5.5`; `docs/algorithmic-discovery/discovery-subsystem.md`
  documents the controlled candidate workspace and artifact handoff contract.
  A 2026-05-20 docs alignment extended the exact `openai/openai/gpt-5.5`
  requirement to `review_agent_profile` for agent-authored code-review
  material.

Validation commands:

- `uv run python scripts/check_discovery_docs.py`

Known gaps:

- No OpenCode harness implementation exists yet.
- No live NAT/OpenCode smoke has been run.

### [x] Phase 1 - Artifact contracts

Define strict artifact schemas for the OpenCode implementation boundary.

Planned work:

- Add Pydantic models for `OpenCodeJobManifest`, `OpenCodeRunRecord`, and
  candidate workspace output summaries.
- Tie every record to `task_packet_id`, `prompt_hash`, input artifact hashes,
  `coding_agent_profile`, run directory, workspace path, timeout, command
  template hash, redaction status, and output hashes.
- Define required outputs: candidate module, candidate metadata, run log,
  file-hash manifest, OpenCode session/output reference, and validation intent.
- Preserve the existing `CodingTaskPacket` contract and extend only where a
  strict artifact field is genuinely needed.

Completion note:

- Completed on 2026-05-13. Added strict Pydantic artifact contracts for
  `OpenCodeJobManifest`, `OpenCodeRunRecord`, and
  `CandidateWorkspaceOutputSummary`; tied OpenCode records to task packet,
  prompt hash, input hashes, coding agent profile, run/workspace paths, timeout,
  command template hash, redaction status, validation intent, and output
  hashes; preserved the existing `CodingTaskPacket` contract.

Validation commands:

- `uv run python -m pytest tests/regression/test_discovery_task_packets.py -v`
- `uv run python -m pytest tests/regression/test_discovery_nat_config.py -v`
- `uv run python -m pytest tests/regression/test_discovery_artifacts.py -v`
- `uv run python -m ruff check src/ tests/`

Known gaps:

- Live OpenCode is not required for this phase.
- No controlled workspace or OpenCode invocation harness exists yet; that is
  Phase 2.

### [ ] Phase 2 - Controlled workspace and OpenCode harness

Implement the repo-owned local harness that invokes OpenCode inside a controlled
candidate workspace.

Planned work:

- Add `src/inventory_lab/discovery/opencode_harness.py`.
- Create a minimal workspace from a task packet, prompt artifact, scaffold
  files, and candidate metadata template.
- Invoke OpenCode with a fixed command shape such as:

  ```bash
  opencode run --model openai/openai/gpt-5.5 --dir <workspace> --format json <prompt>
  ```

- Source model, executable path, timeout, env allowlist, and credential variable
  names from config/environment.
- Reject any job manifest or runtime config whose `coding_agent_profile` does
  not equal `openai/openai/gpt-5.5`.
- Do not use OpenCode dangerous permission bypass flags.
- Use an isolated OpenCode config/home location where practical.
- Validate produced files against an allowlist and hash every accepted output.
- Copy only accepted candidate files into the discovery artifact store for
  review/evaluation.
- Reject path traversal, symlinks, missing outputs, hidden seed leaks, invalid
  metadata, nonzero exits without a candidate artifact, forbidden imports, and
  post-run source-tree side effects.

Validation commands:

- `uv run python -m pytest tests/unit/test_discovery_runtime_guard.py -v`
- Add and run focused harness unit tests.
- Add and run focused model-profile validation tests for the exact
  `coding_agent_profile`.
- `uv run python -m ruff check src/ tests/`

Known gaps:

- The evaluator still provides in-process candidate isolation; stronger OS-level
  candidate execution remains a separate simulator/evaluator isolation project.

### [ ] Phase 3 - NAT registration and implement-candidate workflow

Register narrow NAT functions and workflow config for OpenCode implementation
orchestration.

Planned work:

- Extend `src/inventory_lab/discovery/nat_tools.py` with strict input/output
  schemas and registered declarations for preparing an OpenCode job manifest and
  recording an OpenCode harness result.
- Extend `src/inventory_lab/discovery/nat_register.py` with runtime function
  registrations that read/write only explicit artifacts.
- Add `configs/discovery/nat/implement_candidate.yaml` with `fail_closed: true`,
  declared inputs/outputs, required trace records, and the OpenCode model
  profile.
- Ensure NAT configs that produce candidate implementation or code-review
  artifacts bind to the exact `openai/openai/gpt-5.5` profile and record it as
  `coding_agent_profile` or `review_agent_profile` as appropriate.
- Extend `src/inventory_lab/discovery/nat_runner.py` validation so missing job
  manifests, run records, candidate outputs, failed traces, or failed redaction
  fail closed.
- Keep NAT permissions narrow and preserve existing forbidden permissions around
  simulator, reward, cost, KPI, and hidden seed access.

Validation commands:

- `uv run python -m pytest tests/regression/test_discovery_nat_config.py -v`
- Add and run focused NAT workflow validation tests.
- `uv run python -m ruff check src/ tests/`

Known gaps:

- Live NAT execution should be smoke-tested separately when credentials and NAT
  runtime are available.

### [ ] Phase 4 - CLI orchestration and evaluator handoff

Add a repo command that uses NAT plus the local harness to implement one
candidate and then hand it to existing validation paths.

Planned work:

- Add `inventory-lab discover-implement-candidate <discovery.yaml> --run-dir
  <run_dir> --task-packet <id-or-path>`.
- Add a matching programmatic API in `src/inventory_lab/run.py`.
- Command sequence:
  1. Validate discovery config and task packet.
  2. Run the NAT implement workflow to produce a job manifest and trace.
  3. Execute the local OpenCode harness from the NAT-authored manifest.
  4. Run `discover-review` against the accepted candidate artifact and record
     `review_agent_profile: openai/openai/gpt-5.5` when agent-authored review
     material is requested.
  5. Run `discover-evaluate` only when review passes or an explicitly configured
     compatibility path allows it.
- Store review/evaluator commands and outcomes as artifacts.
- Keep simulator rollout, baseline comparison, scoring, promotion status, and
  champion decisions inside existing repo validation paths.
- Support a fake OpenCode executable or adapter in tests so CI does not require
  live model access.

Validation commands:

- Add and run CLI regression tests with a fake OpenCode executable.
- `uv run python -m pytest tests/regression/test_discovery_review.py -v`
- `uv run python -m pytest tests/regression/test_discovery_evaluator.py -v`
- `uv run python -m ruff check src/ tests/`

Known gaps:

- Live OpenCode execution depends on local OpenCode installation and provider
  credentials.

### [ ] Phase 5 - Validation and rollout readiness

Validate the harness at fake-runtime, mocked-NAT, and live-integration levels.

Planned work:

- Add unit tests for workspace creation, env filtering, command assembly,
  output allowlists, hidden seed redaction, failure categories, and run-record
  hashing.
- Add regression tests for NAT config validation, mocked NAT executor output
  checks, CLI happy path with fake OpenCode, failure paths, and evaluator
  handoff.
- Run focused discovery/NAT validation first.
- Run broad non-GPU validation before completion.
- Record live NAT/OpenCode smoke status separately from simulator evidence.

Validation commands:

- `uv run python -m pytest tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_review.py tests/regression/test_discovery_evaluator.py tests/unit/test_discovery_runtime_guard.py -v`
- `uv run python -m ruff check src/ tests/`
- `uv run python -m pytest -m "not gpu and not slow"`

Known gaps:

- GPU-sensitive simulator claims still require real GPU-visible execution when
  relevant.
- Live NAT/OpenCode smoke should report unavailable credentials/runtime as a gap,
  not as a successful fallback.

## Acceptance Criteria

- `PLAN.md` is populated, Phase 0 docs alignment is complete, and no future
  implementation phase is marked in progress before explicit approval.
- The eventual harness can run a fake OpenCode implementation end to end and
  produce review/evaluator artifacts.
- Live OpenCode execution is config/env driven, traceable, and fail-closed.
- Coding and code-review artifacts record the exact
  `openai/openai/gpt-5.5` profile string.
- NAT/OpenCode cannot become the authority for simulator semantics, KPI scoring,
  baselines, promotion, or hidden-seed decisions.
- Candidate promotion remains human-gated and based on evaluator artifacts only.
