# Plan: OpenShell execution for Arena developer and judge agents

Status: proposed implementation, informed by local validation on 2026-11-26.
This document does not implement the integration. Application code remains
unchanged. The local OpenShell gateway has already been configured for bind
mounts and restarted with the user's authorization.

## Intended result

Run managed developer and judge ACP processes inside OpenShell. Keep the
external manager, Arena API/MCP servers, experiment orchestration, and evaluator
process on the host. Preserve the existing stage pipeline and project-owned
evaluation contract.

| Execution | Project filesystem | Writable storage | Outbound access |
| --- | --- | --- | --- |
| Developer | Checkout read-only | Assigned experiment's run and source directories; private runtime/cache/scratch | Configured model provider and `/mcp-developer/` |
| Judge | Checkout and evaluation evidence read-only | Private ephemeral runtime/cache/scratch | Configured model provider and `/mcp-judge/` |
| Evaluator | Existing host process contract | Existing runner outputs | Existing project runner requirements |
| Manager and Arena | Existing host access | Existing registries and configuration | Existing access |

Read-only for judges describes project access. Agent databases, temporary files,
and connection state still need private writable storage. Judge MCP retains its
existing authority to move or block its assigned experiment.

Repository read access does not imply confidentiality between experiments:
other artifacts in the mounted checkout remain readable. Credentials and
private agent state must stay outside that mount. Evaluation continues to
execute candidate code outside OpenShell; candidate-code containment during
evaluation is a separate change.

## Evidence and limits

The probes and receipts are in [`src/openshell-validation/`](../src/openshell-validation/VALIDATION.txt).
Do not make those local artifacts a production runtime dependency.

Verified on OpenShell CLI/gateway 0.1.8 with the Docker driver:

- Delayed bidirectional stdin/stdout, Unicode JSON preservation, separate
  stderr, EOF handling, and remote exit-code propagation through `sandbox exec`.
- Terminating the local exec CLI removed the remote sleeping test process.
  This establishes one basic cancellation case, not complete descendant cleanup.
- Arena's unchanged `spawn_isolated_agent_process` and ACP callbacks completed
  real Codex ACP initialization, dummy local authentication, session creation,
  and read-only mode selection, including with the actual checkout mounted.
- A read-only checkout mount with writable run/source child mounts produced
  host-visible developer writes. Other checkout writes and judge project writes
  failed with `EROFS`. Numeric host UID/GID worked without chmodding the repo.
- Enforced HTTP rules allowed each role's assigned mock MCP route and rejected
  the other role's route and the manager route with HTTP 403.

Not yet verified: live inference/provider injection, real MCP authentication and
streaming traffic, full model/tool turns, concurrent runs, complete descendant
termination, and restart recovery. Treat these as release checks below.

Local findings that must influence implementation:

- Set `SQLITE_TMPDIR` and `TMPDIR` to permitted private scratch storage. Codex
  initially failed SQLite migration without this setting.
- Policy submission returns before supervisors apply it. Wait for the expected
  effective revision; a fixed sleep is suitable only for a local probe.
- `host.openshell.internal` did not resolve in the tested setup. A reachable
  host address worked. Do not pass Arena's host-loopback URL unchanged.
- The cached Codex adapter emitted `auth/status_update` notifications that the
  installed ACP router did not handle. Session setup succeeded, but compatible
  adapter/library versions and notification handling need a focused check.

## Existing code and responsibilities

Read `inventory-arena/AGENTS.md` before implementation. Keep simulator imports,
policy layouts, candidate validation, and metric semantics out of Arena.

| Location under `inventory-arena/inventory_arena/` | Change |
| --- | --- |
| `config.py` | Typed execution configuration and validation; no arbitrary mount JSON in project config |
| `services/experiments/models.py` | Declare developer endpoint/session requirements in `STAGES` |
| `services/subagents/models.py` | Endpoint choices and durable, non-secret execution identity |
| `services/subagents/backends/protocol.py` | Per-run execution/session context, including resume context |
| `services/subagents/backends/acp/backend.py` | Per-run connections/processes; fresh and resumed session configuration |
| `services/subagents/backends/acp/process.py` | Retain ACP's public stdio connection API and local process-group handling |
| New `services/subagents/backends/acp/runtime/` modules | Host/OpenShell launch preparation, sandbox lifecycle, generated mounts/policy, CLI control calls |
| `services/subagents/runner.py` | Acquire/revoke endpoint credentials for every agent run, open/resume, release before completion |
| `services/subagents/reconciler.py` and `service.py` | Owned resource reconciliation, shutdown, endpoint token resolution |
| `services/api/mcp.py` and `service.py` | Developer endpoint, endpoint-aware authentication, ASGI lifecycle |
| `core.py` | Wire host and sandbox-reachable endpoint URLs |
| `services/subagents/prompts.py` | Correct paths, endpoint names, and allowed developer workflow |

Keep backend selection in the backend factory. Do not add backend class checks
or developer/judge name branches to experiment transition handlers. Select the
execution mechanism through configuration and the access profile through the
stage's session contract. Evaluation remains the process backend.

## 1. Configuration and preflight

Add an optional `execution` discriminated configuration to ACP configurations:
`host` preserves current execution; `openshell` selects sandbox execution.
Keep `type: codex`, `claude-code`, and `acp` as agent/protocol choices. Do not
introduce an evaluator agent or change the evaluator's `process` type.

Proposed shape; field names become public only when implemented and documented:

```yaml
subagents:
  developer:
    type: codex
    execution:
      type: openshell
      gateway: openshell
      workspace: default
      image: registry.example.com/arena/codex@sha256:<digest>
      providers: [arena-model]
  judge:
    type: codex
    permission_policy: deny
    execution:
      type: openshell
      gateway: openshell
      workspace: default
      image: registry.example.com/arena/codex@sha256:<digest>
      providers: [arena-model]
```

Configure the sandbox-reachable Arena base URL once at the application/API
boundary, separately from host-local API URLs. Keep model destinations and
operator-approved launch settings in typed execution configuration. The
subagent name, prompt, and candidate files cannot choose mounts or widen policy.

Preflight before accepting sandboxed dispatches:

1. Verify CLI/gateway compatibility, gateway health, Docker driver capabilities,
   image availability, Landlock enforcement, and provider availability.
2. Verify the gateway is local to the checkout's filesystem. A remote gateway
   cannot bind a client-local path. Reject that combination in the first version.
3. Check configured UID/GID can read the checkout and write the assigned paths.
   Match host ownership; do not repair access with broad chmod or root execution.
4. Verify Arena is reachable from sandboxes, including scheme, port, TLS trust,
   endpoint path and any MCP transport methods. Do not expose all API routes to
   agents merely to make the endpoint reachable.
5. Verify runtime image contains compatible pinned agent/ACP binaries and needed
   project development dependencies. Avoid runtime `npx @latest` downloads.
6. Report a clear unavailable state if these checks fail. Never silently fall
   back to unsandboxed execution.

The local gateway settings are now:

```toml
[openshell.drivers.docker]
allow_driver_config = true
enable_bind_mounts = true

[openshell.drivers.docker.resource_admission]
enabled = false
```

The original is backed up at
`~/.config/openshell/gateway.toml.before-arena-bind-validation`. Bind mounts
require disabling Docker external-resource admission in the tested version;
this changes attachment authorization, not the tested filesystem/network
controls. Arena must therefore generate and validate all mounts itself. Leave
gateway administration out of normal application startup. An operator configures
and restarts the gateway explicitly.

## 2. Per-run runtime and ACP connection ownership

The current ACP backend has one process/connection for all its sessions. Replace
that assumption before assigning experiment-specific filesystem authority.

Use one sandbox and one ACP process per active run. A configured ACP backend
owns a map of execution handles rather than a single shared connection. Each
handle contains run ID, sandbox identity, connection generation, local exec
process, stderr task, ACP capabilities, active session ID, and cleanup state.
Route permissions, activity, stop, and session operations to the handle that
owns the thread. Retain aggregate status for the existing API.

Use a small runtime interface beneath ACP, with host and OpenShell
implementations. It prepares a launch and releases/reconciles its external
resources; it does not parse ACP, build prompts, or move experiments. Reuse
`spawn_isolated_agent_process` for the actual protocol connection:

```text
Arena ACP connection
  -> piped local openshell sandbox exec process
  -> remote agent ACP executable
```

Launch the adapter with an argv list, never interpolated shell command text:

```text
openshell sandbox exec -n <owned-sandbox>
  --no-tty --no-login-shell --timeout 0
  --workdir <mapped-cwd> -- <installed-adapter> <adapter-args>
```

Keep stdout exclusively for ACP. Drain stderr concurrently with bounded memory
and existing activity/log retention. Remove shell startup hooks such as
`BASH_ENV` from the remote environment; `--no-login-shell` alone does not disable
every shell environment hook. Do not enable client-side filesystem or terminal
capabilities that would execute outside OpenShell.

Use CLI lifecycle/stdio operations first because that path was tested. Encapsulate
them so a later SDK transport can replace them. The synchronous Python SDK must
not block Arena's event loop; direct async gRPC would require a separate tested
ACP stream adapter. Neither SDK use nor a new dependency is needed for v1.

## 3. Mount construction and path contract

Before sandbox creation, obtain canonical project/run/source paths from the
owning services and verify they are existing real directories. Reject symlink
components, traversal, paths outside the allowed project roots, and overlap
that would grant writes to the checkout root or another experiment. Recheck
ownership around launch; do not let candidate-selected paths control mounts.

Mount the checkout read-only, then mount only the assigned run/source directories
read-write for a developer. A judge receives no writable project mount. Mount
private agent state separately, outside the checkout and developer outputs.
The fixture tests proved nested writable child mounts work with a read-only
parent mount.

Prefer identical absolute checkout paths inside and outside the sandbox in v1,
provided they do not overlap reserved runtime paths. This keeps persisted job
paths, project scripts, prompt paths, and evaluation handoff references valid
without arbitrary string rewriting. The probe used `/workspace/repo`; add a
test for the selected production path convention. If an alternate root is
supported later, use one explicit mapper for structured paths and retain
host-relative artifact references in registries.

Validate that plan/report destinations needed by developers lie inside writable
experiment directories. A manager-owned plan elsewhere remains read-only. Do
not grant write access to all `plans/` or all experiment output directories.

Private runtime state:

- Developer: per-project, per-experiment, per-configured-agent storage outside
  the repo, writable only by that agent's sandbox. Persist only what is needed
  for session resumption; never mount another experiment's state.
- Judge: fresh per-run working directory and ephemeral state, removed after
  execution is stopped. Keep cwd outside the checkout so project agent config
  is not loaded automatically; provide read-only evidence paths explicitly.
- Both: private scratch/temp/cache paths; `include_workdir: false`; Landlock
  `compatibility: hard_requirement`. Verify every required rule path exists
  and that the effective rules were applied rather than skipped.

The shared host workspace `.venv` may contain host-only interpreter symlinks.
Provide an image-compatible Python environment and pinned dependencies instead
of assuming the mounted host environment will execute. Keep simulator semantics
in Inventory Lab. Development smoke evaluations must work locally with these
dependencies; SSH/Slurm or other remote execution requires a later explicit
egress contract and must not be silently enabled.

## 4. Role-specific network and credential policy

Generate a complete deny-by-default policy for each run. Allow only its model
provider/inference route and its stage-selected Arena endpoint. Restrict HTTP
paths and methods on the shared Arena host/port, including MCP-required GET,
POST, DELETE or streaming behavior as actually supported by the pinned stack.
Do not equate read-only MCP tools with HTTP GET-only access: MCP tool calls use
POST. Cover trailing slash behavior and reject redirects to broader routes.

Set inspected policies to `enforcement: enforce`, not audit. Verify policy is
effective before starting ACP. Use trusted, read-only executable paths in binary
rules and verify the paths used by the installed adapter. Attach approved model
providers without implicitly importing host credentials or extra provider
destinations. Check the final composed policy, including provider-added rules.

Host model credentials stay in OpenShell's provider mechanism. Arena's per-run
MCP token travels only in the injected MCP definition/header, or through an
equivalent tested provider binding; never in argv, logs, prompts, persisted
metadata, or a shared environment file. Keep token hashes in Arena memory and
redact connection errors.

## 5. Developer MCP and endpoint-aware authorization

Add `/mcp-developer/` and its ASGI lifespan alongside the existing endpoints.
Expose an explicit tool list, reusing owning service operations:

- `get_experiment` and paginated `get_experiment_messages` for the bound
  experiment.
- `get_subagent_job` only for jobs belonging to that experiment.
- `list_experiment_metrics` for the configured public metric catalog.

Plans, reports, and candidate files are read from the mounted checkout. Add
other query tools only for a concrete workflow requirement. Do not expose
manager mutations, permission resolution, other experiment lists, run dispatch,
or a generic filesystem/command proxy. Annotations describe tools; an explicit
handler allowlist enforces read-only behavior.

Generalize the current judge credential gate and binding to validate the
credential's endpoint as well as its run/experiment. A live developer token
must fail on `/mcp-judge/`, even when the network fence is bypassed in a test.
Judge tokens likewise cannot authenticate developer requests. Each request
must check current authority, not just authenticate the initial MCP connection.
Reject stale or ended runs, experiment mismatch, missing tokens and cross-run
resource requests. Preserve existing judge move/block current-run checks.

Generate a unique injected server name for each run, recording only its name in
launch metadata. Continue approving injected server calls once under every
permission policy; never use persistent approvals. Revoke tokens on setup
failure, normal completion, cancellation, shutdown, and restart.

## 6. Stage requirements and resumable developer sessions

Set Develop's `session.arena_mcp` to `developer` in `STAGES`; retain Judge's
read-only, isolated, judge-endpoint requirements. Extend the endpoint literal
and remove the current assumption that endpoint injection requires a fresh
isolated thread. Fresh sandbox execution and fresh agent conversation are
different properties and need separate representation.

Extend `new`/`resume` context to carry run identity, paths, stage access
requirements, and freshly injected MCP definitions. The installed ACP library's
`load_session` accepts `mcp_servers`, but the adapter's replacement behavior still
needs a contract test. On each developer run:

1. Create a new sandbox with the current mount/policy contract.
2. Mount only that experiment/agent's retained session state.
3. Mint a fresh endpoint-bound token and injected server name.
4. Load the previous developer thread with the new MCP definitions and cwd.
5. Confirm old server definitions/tokens cannot remain usable. Reapply mode,
   model, title and injected-server approval tracking to this connection.
6. If load or MCP replacement is unsupported, close the attempted session and
   create a fresh session with the existing bounded conversation replay. Preserve
   latest user instructions and existing unconfirmed-input replay rules.

Do not reuse a stale run token to preserve a thread. Do not silently drop
developer MCP access when resuming. Judges always start fresh and never retain
their session directory. Release sandbox resources after every run, while
retaining only authorized developer session storage.

## 7. Dispatch, cancellation, cleanup, and recovery

Dispatch still saves the job before its task starts. Extend execution metadata
with non-secret ownership identifiers: schema version, project identity, run ID,
gateway/workspace, generated sandbox name, returned sandbox ID, image digest,
policy hash and connection generation. Fit within the tested sandbox-name length
limit by hashing IDs. Add labels binding project and run identity; names alone
are insufficient proof of ownership. Keep the subagent registry private.

Creation ordering:

1. Validate paths/configuration; persist launch intent and an owned sandbox name.
2. Create the sandbox with complete policy/mounts; verify readiness and effective
   policy. Handle cancellation during provisioning.
3. Save returned sandbox identity and issue the scoped MCP credential before ACP
   session creation, since the adapter may connect MCP during setup.
4. Start exec/ACP, open or resume the thread, configure it, then invoke the turn.
5. Capture the result without recording the job ended until teardown completes.

Normal teardown and stop must revoke the run credential, release/cancel ACP as
appropriate, terminate its local exec group, stop/delete the owned sandbox, and
verify remote execution is gone before committing the terminal job state.
Use bounded timeouts, cancellation shielding for cleanup, and escalation to
sandbox destruction. A successful CLI delete acknowledgement alone is not proof
that execution stopped. If cleanup cannot be verified, retain explicit durable
cleanup work and block that experiment's next run/evaluation until containment
is established; do not report a clean cancellation while code is still running.

Do not automatically rerun exec after a transport failure: a prompt may have
already started. Lost ACP connections fail the run under existing rules.
Only restart reconciliation creates `INTERRUPTED`. During startup, revoke old
in-memory authority implicitly, reconcile launch intents against exact
project/run-owned sandbox labels and IDs, terminate orphan agent executions,
and then apply existing interrupted-run stage behavior. Never delete unrelated
sandboxes or use `sandbox delete --all`. Evaluation's existing exited-process
receipt recovery remains unchanged.

Exercise every partial-creation boundary, including a sandbox created before
Arena saved its returned ID. Scan both job records and owned gateway resources
so failed persistence cannot leave an untracked worker. Preserve existing
conversation final-response recording and the stop-before-column-change rule.

## 8. Implementation order and review units

1. Add typed execution config/context and mount/policy builders, with local
   execution retaining existing behavior. Document exact supported versions.
2. Refactor ACP connection ownership and add the runtime interface. Establish
   per-run dispatch, activity/permission routing, cleanup and reconciliation
   without changing stage transitions.
3. Add the developer MCP endpoint and endpoint-aware credentials. Extend stage
   session requirements, runner issuance/revocation, and resume injection.
4. Implement OpenShell create/readiness/exec/stop/delete and generated policies.
   Integrate host-visible mount paths and private session storage.
5. Verify pinned agent images, inference routing, real MCP transport, developer
   smoke evaluation and judge decisions with end-to-end tests.
6. Update operator docs, project templates and diagnostics; enable OpenShell
   explicitly for developer/judge entries after acceptance checks pass.

Keep each review unit coherent and merge only with relevant focused tests.
Do not enable the OpenShell configuration for users before lifecycle and
authorization coverage exists. Host mode remains an explicit configuration
choice, never an automatic error fallback.

## 9. Test and acceptance plan

Extend existing `test_subagent_backends.py`, `test_subagent_service.py`,
`test_api_mcp.py`, `test_config.py`, and related lifecycle tests; split new runtime
tests into a dedicated module if needed. Mock CLI calls for deterministic unit
coverage and mark real OpenShell tests as explicit integration tests.

| Area | Required assertions |
| --- | --- |
| Configuration | Host compatibility; invalid process/OpenShell combination; missing gateway/image/provider; no fallback; preset behavior |
| Paths/mounts | Canonical roots, symlinks/traversal/overlap rejection; readonly checkout and writable child mounts; host UID/GID; plan/report permissions |
| Stdio | Delayed two-way traffic, notifications, concurrent output draining, Unicode, EOF, large messages, stderr, exit codes, no shell banners |
| MCP authorization | Exact developer tools; missing/forged/stale tokens; endpoint mismatch; cross-experiment/job access; current-run enforcement |
| Network | Real MCP initialization/tools/list/tools/call and streaming; role/manager/REST/Dashboard route denial; arbitrary egress denial; provider policy composition |
| Resume | Fresh token/server on load; stale server removed; cross-experiment state denied; bounded-history fallback; latest user input replay |
| Concurrency | Two developer runs cannot write each other's paths or share connections/tokens; judge state remains separate |
| Cancellation | ACP cancellation during a turn; CLI SIGTERM/SIGKILL; remote children/grandchildren; stop during provisioning; no evaluation while worker lives |
| Recovery | Crash after every persisted launch boundary; gateway restart; failed deletion; owned orphan cleanup; unrelated sandboxes preserved |
| Handoff | Developer artifact visible to unchanged evaluator; evaluation process remains on host; judge reads receipt and moves through owning service |

Run package checks after focused tests:

```bash
uv run --directory inventory-arena python -m ruff check inventory_arena tests
uv run --directory inventory-arena python -m mypy inventory_arena
uv run --directory inventory-arena python -m pytest
```

Release acceptance requires an actual model/tool turn for each supported agent,
real per-run developer/judge MCP credentials, developer smoke evaluation and a
complete Develop → Evaluate → Judge cycle. Use an isolated test project and
explicitly bounded inference budget. Never reuse official reserved evaluation
seeds for smoke checks. Existing simulator tests need not be broadened unless
the implementation changes simulator-facing behavior.

## 10. Documentation, rollout, and rollback

Update `docs/development/architecture.md`, the Arena reference and configuration
docs, project template instructions/agent skills, and scoped AGENTS guidance for
the final session and endpoint contracts. Document image construction, dependency
pinning, local gateway setup, UID/GID, address/TLS mapping, allowed development
evaluation, state retention, logs, reconciliation, and the admission setting's
scope. Diagnostics must distinguish gateway, mount, policy, provider, MCP and
ACP failures without leaking credentials.

Roll out in an isolated project, then explicitly opt selected agent entries
into OpenShell. Expose sandbox identity and cleanup failures in existing run
activity, with no raw agent thoughts or secrets. Keep sandbox logs separate
from ACP stdout and project-owned evaluation receipts.

Rollback: stop and verify all owned sandbox executions, revoke run credentials,
switch configured agents to host execution explicitly, and apply existing run
interruption/retry rules. Retain experiment outputs and developer session state
unless separately removed. Restore the gateway backup and restart only if the
operator also wants bind mounts disabled; do not overwrite later operator edits.

## References

- [OpenShell 0.1.8 Docker mounts and driver configuration](https://docs.nvidia.com/openshell/v0.1.8/how-it-works/sandboxes/runtimes#docker-mounts)
- [Gateway configuration and resource admission](https://docs.nvidia.com/openshell/v0.1.8/how-it-works/gateways/configuration)
- [Policy schema](https://docs.nvidia.com/openshell/v0.1.8/how-it-works/policies/schema)
- [Local validation report](../src/openshell-validation/VALIDATION.txt)
