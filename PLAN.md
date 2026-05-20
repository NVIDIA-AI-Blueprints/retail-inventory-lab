# Plan: OpenCode Candidate Harness as Narrow NAT Functions

> Temporary CPU note, 2026-05-20: `configs/simulator/gpu_batched.yaml` is
> currently pointed at CPU so this GPU-less machine can run validation. When
> returning to a GPU machine, change it back to the GPU settings before using
> GPU-scale runs.

## Current Phase

**Current Phase: Phase 5 - Validation and rollout readiness [x]**

For this OpenCode/NAT candidate harness roadmap, `PLAN.md` is the canonical
current-phase source.

Phase 5 is complete. No next phase remains in this OpenCode/NAT candidate
harness roadmap; future work requires a new human-approved `PLAN.md` update.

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
- The Phase 2 plan did not resolve a Phase 1 schema vs. workflow contradiction
  in `OpenCodeJobManifest`: the validator requires non-empty `output_hashes`
  but the manifest is the pre-run handoff into the harness, so a NAT-authored
  manifest cannot validate before the harness produces outputs. Phase 2 now
  records the resolution explicitly: NAT writes the manifest as pre-run intent
  with empty `output_hashes`, the harness finalizes the same manifest in place
  with populated hashes after accepting outputs, and the validator is relaxed
  to allow an empty `output_hashes` map until the paired run record reaches
  `status == "succeeded"`.
- The Phase 2 plan promised to reject post-run source-tree side effects and to
  run OpenCode with an env allowlist without naming a detection method or
  process posture. Phase 2 now requires a pre/post source-tree hash-manifest
  diff outside the workspace and run directory, a `subprocess.run` invocation
  with a list `argv` and `shell=False`, a strictly additive environment built
  from an empty base plus an explicit allowlist, and a forbidden-string scan
  that asserts the credential value never appears in prompts, manifests, run
  logs, hashed inputs, or copied artifacts.
- The Phase 2 plan was silent on hidden-seed redaction over workspace inputs
  even though the manifest validator requires `redaction_status: passed`.
  Phase 2 now requires `find_seed_id_leaks` to be applied against every file
  written into the workspace, against accepted outputs, and against the
  captured OpenCode session output before the manifest's `redaction_status`
  may flip to `"passed"`. The prompt must be delivered to OpenCode through a
  workspace file rather than inline `argv` text.

Medium-priority changes identified and applied:

- Supporting architecture docs must describe the repo-owned OpenCode harness
  rather than an unconstrained external coding agent.
- Supporting docs must include the completed Phase 1 artifact contracts and the
  upcoming `discover-implement-candidate` / `implement_candidate.yaml`
  integration path so they match the roadmap.
- The Phase 2 plan deferred a fake OpenCode adapter to Phase 4 even though
  Phase 2 unit and regression tests cannot run without one. Phase 2 now owns
  an `OpenCodeProcessRunner` Protocol (or an `opencode_executable` path that
  may point at a shell script in tests) with a deterministic fake used by
  every Phase 2 test.
- The Phase 2 plan did not specify the OpenCode tool/MCP posture, the prompt
  artifact path, the session output capture, the workspace lifecycle, the
  accepted-output size caps, the central coding-profile constant, or the
  `FailureCategory` mapping for each rejection. Phase 2 now records each of
  these as explicit planned work so the harness implementation cannot drift
  from the non-negotiable constraints in this plan.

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

### [x] Phase 2 - Controlled workspace and OpenCode harness

Implement the repo-owned local harness that invokes OpenCode inside a controlled
candidate workspace.

Planned work:

- Add `src/inventory_lab/discovery/opencode_harness.py`.
- Introduce a central coding-profile constant
  (`OPENCODE_REQUIRED_CODING_PROFILE = "openai/openai/gpt-5.5"`) imported by
  the harness, manifest validation, NAT registration, and review record paths
  so the exact identifier is never re-encoded.
- Resolve the `OpenCodeJobManifest` pre-run vs. post-run contract before any
  harness code runs:
  - NAT writes the manifest as pre-run intent with declared `required_outputs`
    and `allowed_output_paths` but empty `output_hashes`.
  - The harness finalizes the same manifest in place after accepting outputs
    and populates `output_hashes` alongside the paired `OpenCodeRunRecord`.
  - The Phase 1 validator is relaxed to allow an empty `output_hashes` map
    until the run record reaches `status == "succeeded"`, at which point the
    populated map is required.
- Materialize a controlled workspace at
  `<run_dir>/opencode/<task_packet_id>/` from explicit artifacts only: the
  redacted task packet, the redacted prompt artifact, allowed scaffold files,
  the candidate metadata template, and approved config or search/validation
  summaries. Before any file is written, run `find_seed_id_leaks` against the
  content using the resolved hidden seed IDs (`NAT_HIDDEN_SEED_IDS_ENV`) and
  fail closed with `hidden_seed_access` on any match. The manifest's
  `redaction_status` may only flip to `"passed"` after every workspace input,
  accepted output, and captured session output has been scanned.
- Deliver the prompt to OpenCode through a workspace file (e.g. `prompt.md`)
  rather than inline `argv` text. The exact passing mechanism (stdin
  redirect, prompt-file flag, or session file) is set in config; the prompt
  is never shell-interpolated.
- Invoke OpenCode through `subprocess.run` with a list `argv` and
  `shell=False`. The harness is the only sanctioned subprocess in
  `src/inventory_lab/discovery/`; `shell=True` is forbidden. The fixed
  command shape is:

  ```bash
  opencode run --model openai/openai/gpt-5.5 --dir <workspace> --format json
  ```

- Source model name, executable path, timeout, env allowlist, credential
  variable name, OpenCode config/home location, allowed safe-mode flag set,
  output size caps, and `OpenCodeProcessRunner` selection from
  config/environment. Reject any job manifest or runtime config whose
  `coding_agent_profile` does not equal the central
  `OPENCODE_REQUIRED_CODING_PROFILE`.
- Start the subprocess from an empty environment and add only the explicit
  allowlist (e.g. `PATH`, an `HOME` pointing at the isolated OpenCode config
  home, the credential variable named in config such as `inf_key`, and any
  OpenCode-required vars). Block ambient `OPENAI_API_KEY`, `AWS_*`, `GIT_*`,
  `HF_*`, and other secrets unless explicitly allowlisted. Run a
  forbidden-string scan that asserts the credential value never appears in
  prompts, the workspace, the manifest, the run record, the run log, the
  file-hash manifest, or any copied artifact.
- Run OpenCode against an isolated config/home location with a pinned,
  enumerated safe-mode tool/MCP posture: disable OpenCode shell and network
  tools, disable MCP servers, and forbid the documented dangerous-permission
  bypass flags. The allowed flag set is recorded in artifacts.
- Define an `OpenCodeProcessRunner` Protocol (or accept an
  `opencode_executable` path that may point at a shell script in tests) so
  Phase 2 unit and regression tests use a deterministic fake without
  requiring a live `opencode` binary. The default implementation runs the
  real OpenCode subprocess.
- Validate produced files against an allowlist, reject path traversal and
  symlinks, enforce configurable maxima for per-file size, total accepted
  bytes, and accepted file count, and hash every accepted output into the
  file-hash manifest before any copy. Capture OpenCode's JSON event stream
  as the session output by redirecting subprocess stdout to a workspace file
  and use that file's relative path and hash to populate
  `opencode_session_output_reference` and `opencode_session_output_hash`.
- Snapshot a hash manifest of the repo before invocation (excluding
  `<workspace_path>` and `<run_dir>`), re-diff after the subprocess exits,
  and fail closed on any change outside the workspace with category
  `forbidden_side_effect`.
- Map each rejection to a `FailureCategory` on the `OpenCodeRunRecord`:
  - timeout exceeded -> `timeout`.
  - missing required output, invalid metadata, or forbidden import ->
    `static_check_failed`.
  - path traversal, symlink, non-allowlisted edit, post-run source-tree
    diff, or size-cap overflow -> `forbidden_side_effect`.
  - hidden seed leak in workspace inputs, accepted outputs, or session
    output -> `hidden_seed_access`.
  - non-zero exit with no candidate artifact -> `import_failed`.
  - accepted-bytes overflow against the configured memory budget ->
    `memory_budget_exceeded`.
- Copy accepted candidate files into
  `artifacts/discovery/<run_id>/<candidate_id>/` while leaving the workspace
  (including any rejected files) in place for debugging. The file-hash
  manifest is computed before the copy and persisted alongside both copies.

Completion note:

- Completed on 2026-05-20. Added the repo-owned OpenCode harness with a
  controlled workspace, pre-run manifest handling, prompt-file delivery,
  deterministic fake runner support, fixed `shell=False` subprocess execution,
  env allowlisting, isolated `HOME`, safe-mode flag enforcement, command
  template hash verification, credential and hidden-seed scans, accepted-output
  allowlist/size caps, session-output capture, source-tree side-effect
  detection, artifact copying, output summaries, finalized job manifests, run
  records, required review-agent profile preservation, and failure-category
  coverage for Phase 2 rejection paths.

Validation commands:

- `uv run python -m pytest tests/unit/test_discovery_runtime_guard.py -v`
- `uv run python -m pytest tests/unit/test_opencode_harness.py -v`
- `uv run python -m pytest tests/regression/test_discovery_opencode_redaction.py -v`
- `uv run python -m pytest tests/regression/test_discovery_artifacts.py -v`
- `uv run python -m ruff check src/ tests/`
- Closeout also ran `uv run python -m pytest tests/regression/test_discovery_nat_config.py -q`
  because Phase 2 tightened review/NAT-adjacent profile records.

Phase 2 tests must use the `OpenCodeProcessRunner` fake; no test in this
phase may require a live `opencode` binary.

Known gaps:

- The evaluator still provides in-process candidate isolation; stronger OS-level
  candidate execution remains a separate simulator/evaluator isolation project.
- OpenCode runs as an unsandboxed child process. Phase 2 isolation is
  restricted to the workspace CWD, a wall-clock timeout, the env allowlist,
  the credential forbidden-string scan, the output allowlist with per-file,
  total-byte, and total-count caps, hidden-seed redaction on every workspace
  input and accepted output, the OpenCode tool/MCP safe-mode posture, and a
  pre/post source-tree hash-manifest diff. OS-level sandbox primitives
  (cgroups, seccomp, network namespaces) remain out of scope for this phase.
- Live OpenCode/NAT integration remains out of scope for Phase 2; Phase 2 tests
  intentionally use the deterministic `OpenCodeProcessRunner` fake.

### [x] Phase 3 - NAT registration and implement-candidate workflow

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

Completion note:

- Completed on 2026-05-20. Added strict NAT schemas and registrations for
  preparing pre-run OpenCode job manifests from explicit task-packet artifacts
  and recording validated OpenCode harness results; added
  `configs/discovery/nat/implement_candidate.yaml` with fail-closed trace and
  artifact requirements using `openai/openai/gpt-5.5`; extended NAT result
  validation for OpenCode manifests, run records, output summaries, candidate
  outputs, trace status, and hidden-seed redaction. NAT remains an artifact
  orchestration boundary and does not run rollouts, score candidates, expose
  hidden promotion seeds, or change simulator/evaluator semantics.

Validation commands:

- `uv run python -m pytest tests/regression/test_discovery_nat_config.py -v`
- Add and run focused NAT workflow validation tests.
- `uv run python -m ruff check src/ tests/`
- `uv run python -m pytest tests/regression/test_discovery_artifacts.py tests/regression/test_discovery_task_packets.py tests/unit/test_opencode_harness.py tests/regression/test_discovery_opencode_redaction.py -v`
- `uv run python -m pytest --collect-only -q`
- `uv run python -m pytest -m "not gpu and not slow"`

Known gaps:

- Live NAT execution should be smoke-tested separately when credentials and NAT
  runtime are available.

### [x] Phase 4 - CLI orchestration and evaluator handoff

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

Completion note:

- Completed on 2026-05-20. Added `inventory-lab
  discover-implement-candidate <discovery.yaml> --run-dir <run_dir>
  --task-packet <id-or-path>` and the matching `run.py` API. The implementation
  validates the discovery config and task packet, requires the NAT implement
  workflow to produce an OpenCode job manifest and trace, executes the local
  OpenCode harness, runs existing `discover-review`, gates evaluator handoff on
  accepted review unless explicit legacy compatibility is requested, and writes
  an implementation handoff artifact with review/evaluator commands and
  outcomes. Regression coverage uses fake NAT plus a fake OpenCode adapter so
  CI does not require live model access.

Validation commands:

- `uv run python -m pytest tests/regression/test_discovery_implement_candidate.py tests/smoke/test_cli.py -q`
- `uv run python -m pytest tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_review.py tests/regression/test_discovery_evaluator.py tests/smoke/test_cli.py -v`
- `uv run python -m pytest tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_artifacts.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_implement_candidate.py -q`
- `uv run python scripts/check_discovery_docs.py`
- `uv run python -m pytest --collect-only -q`
- `uv run python -m pytest -m "not gpu and not slow"`
- `uv run python -m ruff check src/ tests/`

Known gaps:

- Live OpenCode execution depends on local OpenCode installation and provider
  credentials.
- Live NAT/OpenCode smoke remains a Phase 5 readiness activity when credentials
  and runtime are available.

### [x] Phase 5 - Validation and rollout readiness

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

Completion note:

- Completed on 2026-05-20. Phase 5 added live OpenCode smoke coverage and a
  full live NAT CLI plus OpenCode smoke. The local NAT command is available as
  `.venv/bin/nat` through `uv run nat`; the full smoke invokes the native NAT
  CLI, writes the `implement_candidate.yaml` trace and OpenCode manifest,
  executes the real `opencode` binary through the repo harness, and requires
  generated candidate source, accepted `discover-review`, and passed static
  `discover-evaluate` before writing a success status artifact. The configured
  `inf_key` credential name is loaded from `.env` without logging the value.
  The harness command/config posture is aligned with the real OpenCode 1.15
  CLI: `--pure`, a workspace-local immutable `opencode.json`, denied
  shell/web/task and external-directory permissions, disabled MCP/plugins, and
  an explicit backend model id preserving `openai/openai/gpt-5.5`. Focused
  tests now cover immutable OpenCode config handling, prompt-file command
  assembly, dangerous permission bypass rejection, missing generated-code
  failure handoff, deterministic NAT manifest payload creation, canonical live
  task-packet review hashing, and live smoke gates. Simulator rollout, scoring,
  baseline comparison, and promotion authority remain in existing
  review/evaluator paths.

Validation commands:

- `uv run python -m pytest tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_review.py tests/regression/test_discovery_evaluator.py tests/unit/test_discovery_runtime_guard.py -v`
- `uv run python -m pytest tests/unit/test_opencode_harness.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_live_opencode_smoke.py -q`
- `uv run python scripts/run_live_opencode_smoke.py --run-dir artifacts/discovery/live_opencode_smoke_phase5_full_model --timeout-sec 180`
- `uv run python scripts/run_live_nat_opencode_smoke.py --run-dir artifacts/discovery/live_nat_opencode_smoke_phase5_pass2 --timeout-sec 300`
- `INVENTORY_LAB_RUN_LIVE_OPENCODE=1 uv run python -m pytest tests/regression/test_discovery_live_opencode_smoke.py -q`
- `INVENTORY_LAB_RUN_LIVE_NAT_OPENCODE=1 uv run python -m pytest tests/regression/test_discovery_live_opencode_smoke.py::test_live_nat_opencode_smoke_runs_cli_and_generates_candidate_source -q`
- `uv run python -m ruff check src/ tests/`
- `uv run python scripts/check_discovery_docs.py`
- `uv run python -m pytest --collect-only -q`
- `uv run python -m pytest -m "not gpu and not slow"`

Known gaps:

- GPU-sensitive simulator claims still require real GPU-visible execution when
  relevant.
- Live smoke evidence is static-scan readiness evidence only, not simulator
  ranking or promotion evidence.

Live evidence:

- Live OpenCode smoke passed and wrote
  `artifacts/discovery/live_opencode_smoke_phase5_full_model/opencode/live_smoke_status.json`
  with generated candidate code hash
  `7e4cdec8a057834cd40b61bc5ed998887ee782af84070331a961a44bb6270696`.
- Full live NAT CLI plus OpenCode smoke passed and wrote
  `artifacts/discovery/live_nat_opencode_smoke_phase5_pass2/opencode/live_nat_opencode_smoke_status.json`
  with NAT trace
  `artifacts/discovery/live_nat_opencode_smoke_phase5_pass2/nat/traces/discovery_nat_implement_candidate.jsonl`,
  accepted review, passed static evaluation, and generated candidate code hash
  `a425b01548572876dfdad06004113abdfe24182d446bdb06b200fc1c3902d92e`.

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
