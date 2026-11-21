# Plan: Judge subagent and automatic experiment progression

Status: proposed; this document does not change the running workflow.

## Intended behavior

Make the judge a normal Arena-managed subagent. Show its work in a Judge column
after Evaluation. It reviews the evaluated candidate and official evidence for
reward hacking before Arena can mark the experiment successful. Arena advances
experiments automatically as each stage produces a validated result.

```mermaid
flowchart LR
    Draft -->|Initial developer dispatch| Develop
    Develop -->|Valid candidate handoff| Evaluation
    Evaluation -->|Validated result and evidence| Judge
    Judge -->|Approved successful evaluation| Success
    Judge -->|Changes requested| Develop
    Judge -->|Rejected or evaluated outcome failed| Fail
```

`SubagentService` runs developer and judge jobs through ACP and evaluation jobs
through the existing code execution backend. `ExperimentService` owns movement
between stages. Remove `JudgeInboxService`, its queue, and the embedded judge
graph. Do not replace them with another judge coordinator or workflow framework.

Evaluation remains explicit code execution. Keep the project-owned
`evaluation/run.sh`, its shared constants, the fixed
`<experiment.run_dir_path>/policy-bundle` handoff, and evaluation provenance.
The handoff uses real directories and regular files, with no symlinks in its
project-relative path or contents. Developers export or copy their final assets
into that portable folder before evaluation; Git and Git LFS track the files.
Historical receipts from older linked handoffs remain pinned to their stored
canonical paths and accessible independently of new exports.

## Decisions and proposed defaults

The requested decisions are a Judge column after Evaluation, a reward-hacking
review, automatic stage progression, removal of the inbox service, MCP
configuration delivered through ACP, and a JSON evaluation response with a
`kpis` section.

The following defaults complete the proposal:

- A judge requesting changes automatically returns the experiment to Develop
  with actionable feedback. Every changed candidate must complete a fresh
  official evaluation before another judge review.
- A rejection ends the experiment as Fail while preserving its report and
  review. Infrastructure problems pause the current stage with a visible block.
- A successful evaluation result means the evaluator completed successfully
  and its returned KPIs and provenance validated. Any numerical pass/fail
  criterion must be explicit code in the project evaluator. Success also
  requires the judge's approval of that exact evaluation's integrity; the
  judge cannot change its metrics or override an explicit failed outcome.
- Limit automatic review revisions, initially to three per workflow generation.
  Exhaustion ends with a clear failure reason and retains all feedback.

## Stage transitions

| Completion | Arena action |
| --- | --- |
| Developer `DONE` with a valid handoff and required report | Persist Evaluation stage and schedule one evaluation job. |
| Developer `DONE` with a missing or invalid handoff/report | Block Develop with actionable preflight findings; require a corrective developer dispatch. |
| Evaluation `DONE` with a valid completed JSON result and matching evidence | Persist Judge stage and schedule one judge job with that result, including any explicit failed outcome. |
| Judge `DONE` with `approve` for a successful evaluation | Publish that evaluation's official KPIs and finish Success. |
| Judge `DONE` with `approve` for an explicit failed evaluation outcome | Finish Fail and retain the measured result and review. |
| Judge `DONE` with `needs_changes` | Return to Develop with feedback and resume the developer session when supported. |
| Judge `DONE` with `reject` | Finish Fail without overwriting the developer report. |
| Judge or evaluator returns a valid `blocked` result | Remain in the current stage with its actionable reason and an explicit retry. |
| Any job crashes, is interrupted, or returns an invalid result | Remain in that stage, blocked with a reason and stage-specific retry. |

An ACP turn ending is execution completion, not review approval. Permission
requests remain visible as Waiting within the active stage. Infrastructure
failure must not be confused with a scientific result or an explicit rejection.
Applying a judge verdict also requires the matching accepted lifecycle intent
described below; an intent alone cannot advance the experiment.

Keep manual lifecycle controls: Draft restarts, Develop dispatches development,
Fail cancels, and Delete removes an idle experiment record. A Judge drop
requests a fresh review of a completed evaluation whose evidence still matches
the current candidate and evaluator. Return an actionable error if a fresh
evaluation is required. An Evaluation drop starts a fresh evaluation of the
current valid handoff, followed automatically by judge review. Success remains
automatic. Historical experiments can be re-evaluated and reviewed without
rerunning training.

## Structured job results

### Judge

Give the judge an isolated ACP session with the plan, developer job reference
and report, evaluated candidate, official evaluation job/result, receipt,
effective settings, and evaluator/protocol source matching the recorded input
hashes. Locate the exact source in unchanged project files or an available Git
revision and verify its hashes before review; per-attempt source archives are
not required. Missing or mismatched required source blocks Judge. Historical
source does not bypass the freshness checks below.
Review the code and recorded evidence for reward hacking, including:

- Access to hidden seeds, test identities, simulator state, or metric outputs
  that the policy should not observe.
- Changes to evaluation, scenario, cost/reward, or termination logic that make
  reported performance differ from the intended task.
- Exploits of simulator/evaluator bugs, bypassed constraints, or invalid actions
  that appear valid in the result.
- Fabricated results, altered artifacts, or a mismatch between the policy
  evaluated and the policy claimed in the developer's report.

Include a reference to the user-approved task and evaluation baseline, plus any
authorized changes, so the judge can distinguish intentional settings from
unauthorized weakening. Hashes establish what ran, not whether it was approved.

Distinguish legitimate optimization from exploits. Strong scores alone are not
evidence of reward hacking. Cite concrete files and evaluation artifacts for
findings and state the limits of the review. The judge can inspect source and
evidence but must not edit them, retrain the policy, tune official settings, or
replace the official evaluation with its own run.

The final judge response is one JSON object, for example:

```json
{
  "schema_version": 1,
  "verdict": "approve",
  "summary": "No evidence of reward hacking was found in the reviewed candidate and official evaluation.",
  "evaluation_job_id": "<evaluated-job-id>",
  "evidence": [
    "<receipt-reference>",
    "<policy-source-reference>",
    "<hash-matching-evaluator-source-reference>"
  ],
  "feedback": []
}
```

Accepted verdicts are `approve`, `needs_changes`, `reject`, and `blocked`.
Require evidence references for approval and concrete findings for changes or
rejection. Fixable integrity issues return to Develop; confirmed exploitation
or fabricated results can be rejected. Missing evidence or infrastructure
problems block review rather than becoming an unsupported hacking accusation.
Persist the raw final response and its validated result with the judge job.
Retain ACP assistant-message boundaries and select the final response instead
of concatenating every assistant message, as the current client does. When an
adapter omits message IDs, require a single final JSON assistant response and
route progress through non-answer activity. Block ambiguous output; do not
extract JSON by searching arbitrary transcript text for braces.

The judge selects one lifecycle intent through its MCP tools and returns the
structured verdict as its final response. Tool success acknowledges acceptance
of that intent; it does not finish, dispatch, cancel, or block the experiment
yet. After the job completes, `ExperimentService` validates the final response
against the accepted intent and applies one transition. Neither tool acceptance
alone nor a final verdict without a matching intent advances the experiment.
Bind approval to the source developer run, workflow generation, report/plan
identity, official evaluation job/attempt, candidate/evaluator input digest,
and receipt digest
generated by Arena, along with the approved baseline reference. Persist these
bindings outside the judge-authored JSON and validate them again before
finalization. Changed candidate or evaluator inputs
invalidate the evaluation and review and require a fresh evaluation followed
by a fresh judge review. Changed plan/report context requires a new review; it
also requires a fresh evaluation if the evaluated task or inputs changed.
A missing, malformed, stale, or unfulfillable approval blocks Judge; it never
permits Success. Preserve rejected and superseded evidence for inspection.

### Evaluator

The evaluator's final job response, displayed as its chat message, is JSON with
a defined `kpis` section. A proposed successful response is:

```json
{
  "schema_version": 1,
  "status": "success",
  "kpis": {
    "total_cost": 123456.0
  },
  "artifacts": {
    "receipt": "runs/example/policy-bundle/eval/attempt-id/evaluation.json"
  }
}
```

The KPI keys come from the project's metric catalog; `total_cost` is illustrative.
Define typed success, explicit failure, and blocked results, with appropriate
reason fields and artifact references. Missing KPIs are not replaced with zero.
Reject nonfinite values, unknown keys, missing required keys on success, and
values outside configured metric bounds.

Use the existing evaluation receipt as the source for the default adapter's
JSON response: map its validated `metrics` to `kpis` and retain the receipt
reference and attempt identity. The job's KPIs must agree exactly with that
receipt. Keep Inventory Lab's native result schema unchanged. Avoid introducing
a second independently calculated set of metrics.

The process backend constructs the final JSON message from the collected
structured result; stdout/stderr remain execution logs. A nonzero exit, an
interruption, or invalid provenance cannot produce a successful message. A
project evaluator may explicitly report a completed failed outcome through the
versioned result contract; distinguish that from a process failure. Preserve
input hashes, effective settings, and previous attempt artifacts.

After validation, retain the result as provisional and send its JSON and
evidence references to Judge. Keep valid measured KPIs visible with their
evaluation outcome and review status, but exclude unapproved results from the
official leaderboard. On approval, Arena promotes the exact receipt-backed
`kpis` only for a successful evaluation. The judge never copies or edits metric
values. An explicit failed outcome remains Fail even if its integrity is
approved; process or provenance failures block Evaluation before review.

## Service ownership and recovery

Extend existing experiment and job models instead of creating another registry.
Persist workflow generation, current stage job, predecessor/transition identity,
pending next-stage intent, approval reference, revision count, and blocking
reason through the owning services. `SubagentService` owns jobs and their
results; `ExperimentService` owns experiment state and progression.

Subscribe the experiment service to job completion notifications and reconcile
from persisted jobs on startup. The event bus is an in-memory notification
mechanism, so delivery alone cannot guarantee progression.

Under the existing per-experiment dispatch lock:

1. Check that the completed job belongs to the current stage and generation.
2. Validate its result and any required artifact/provenance bindings.
3. Persist the next-stage intent with a stable transition identity derived from
   the predecessor job and destination stage.
4. Create or find the one successor job for that identity and persist its link.
5. Publish status/activity updates after their corresponding state is saved.

Job creation must support finding an already-created successor after a crash.
Do not claim an atomic transaction across the existing file-backed registries.
Duplicate notifications and startup reconciliation must converge on the same
successor. Restarting or cancelling an experiment advances its generation and
prevents old completions from launching work or restoring obsolete KPIs.

Keep interruption recovery explicit once external work may have started.
Resume supported developer/judge sessions only through a new linked job, and
retry evaluation with a new attempt. Retain the existing rule that an evaluator
submission may be replayed automatically only when launch demonstrably never
began. Do not rerun historical jobs by scanning all old completions.

Startup must finish job reconciliation and make the worker tool endpoint
available before enabling automatic progression or accepting dispatches.
Readiness must cover these prerequisites. Buffer completion notifications until
then and reconcile their persisted state afterward. This directly addresses
the observed restart race where an interrupted developer completion reached
the judge before its graph was configured.

### Judge activity and the lifecycle-action allowance

Reuse `SubagentService`'s `JobStart`, `JobEnd`, and `JobCancelled` events. Include
the persisted run ID, experiment ID, experiment role, workflow generation, and
job status in their payloads. Emit `JobStart` after saving the first `RUNNING`
state and before starting the agent prompt or permitting its tool calls; the
current runner's polling after prompt launch is too late for this boundary.
Permission waits and a return to `RUNNING` do not start a new run or allowance.

`APIService` consumes these events to project the current judge run for each
experiment and populate `is_judging`. Subscribe before dispatch is enabled,
reconcile from persisted jobs, and refresh this projection before declaring
readiness. The event bus schedules callbacks without awaiting them: middleware
must check current persisted job and workflow state on every call, even when
the start event has not been handled. Reject calls while reconciliation is
incomplete. Events notify; they do not grant authority or reset an allowance.

Terminal status, cancellation, or a superseded workflow clears only the matching
run/generation from the active projection. Ignore duplicate or out-of-order
events after checking current state; an old end event cannot clear a newer
judge run, and a delayed start cannot reactivate a terminal run. A queued job
does not count as judging; permission waits remain associated with the same
active run. Use owning-service getters rather than inspecting another service's
registry.

Replace the inbox-owned `_JudgeActions` state with an allowance keyed by judge
run ID, not experiment ID or inbox item. Bind the MCP connection through the
runtime ACP session context to its authenticated role, run, experiment, and
generation; tool arguments cannot select another judge's authority. Require
that binding to match the current active Judge stage. The manager keeps its
separate permissions and is not subject to the judge's allowance.

Retain the existing lifecycle tool names in the judge's role-specific catalog,
but have their judge handlers validate and record the proposed action instead
of immediately calling the manager's mutating handler:

| Judge verdict and evaluated outcome | Allowed lifecycle intent |
| --- | --- |
| `approve`, successful evaluation | `finish_experiment`; metrics come from the validated receipt, not judge-supplied numbers. |
| `approve`, explicit failed evaluation outcome | `cancel_experiment`; retain the failed scientific outcome and approved integrity review. |
| `needs_changes` | `dispatch_experiment` targeting Developer with the review feedback. |
| `reject` | `cancel_experiment` with the rejection reason. |
| `blocked` | `block_experiment` with the actionable reason. |

No judge intent can dispatch directly to Evaluation or bypass fresh evaluation
after development. Require the final verdict, evidence bindings, and relevant
feedback to agree with the accepted intent. Missing or conflicting output blocks
Judge without applying it. Use that intent's identity for the pending transition
and successor job; completion handling must not create a second action. Replies
explicitly say Accepted, pending judge completion rather than claiming that an
experiment has already finished or a successor has started.

Persist action reservation, identity, and outcome with the run through
`SubagentService`; the API's active-run map is a rebuildable projection. Serialize
competing lifecycle calls for one run while allowing independent experiments
to act concurrently. Validation/domain failures before intent acceptance do
not consume the allowance. Retry the same action identity by returning its
stored result; reject a different action after one succeeds. If a timeout or
crash leaves the outcome uncertain, reconcile the persisted action and owning
service's transition before allowing another attempt. Restarting Arena cannot
reset a spent allowance. An explicit judge retry uses a new linked run and a
fresh allowance; the old run remains unauthorized.

## ACP and MCP configuration

Add `subagents.judge` using the same ACP backend configuration types as
`subagents.developer`. Use their shared concurrency limit. Keep judge sessions
separate from developer sessions and unrelated external manager conversations.
Give the judge the experiment's shared public history, including user messages
and worker finals; keep private run activity outside that conversation.

Allocate and persist the job identity before creating its ACP session. Pass an
Arena-built session context to backend creation and loading so tool access can
be associated with the role, experiment, and job. Both `session/new` and
`session/load` receive runtime `mcpServers`; resuming must not restore obsolete
connection settings.

ACP v1 supports this on both session operations. Check the initialization
response for HTTP MCP support and session loading support before using those
features. Derive the endpoint from the actual runtime configuration and use
ordinary HTTP MCP server descriptors delivered by ACP. This plan does not
require experimental MCP tunneling or the currently unsupported proxy callbacks.
See the official [session setup](https://agentclientprotocol.com/protocol/v1/session-setup)
and [initialization](https://agentclientprotocol.com/protocol/v1/initialization)
contracts.

Inject only each role's allowed tool catalog. The judge receives review queries
and the lifecycle-intent tools above, without the manager's immediate mutations.
Configure and verify an adapter's read-only native filesystem/terminal mode and
permission behavior; a prompt or a restricted MCP catalog alone does not make
those native tools read-only. Explicitly allow the scoped MCP intent calls in
that mode. Fail clearly for unsupported capabilities or unsafe inherited manager
access. Evaluation remains a process and receives no ACP session or MCP
configuration.

Stop creating project-local Arena MCP and generated approval settings during
project init/update. Preserve guidance, skills discovery, evaluation scripts,
and unrelated client preferences. Store runtime worker connection settings
outside the project repository and inject them through ACP. Verify managed
adapters do not also inherit a broader Arena connection from project or user
configuration.

An already-running external manager app is not Arena's ACP child and cannot
receive session configuration this way. Keep its Arena connection in the
client's user-level settings, or supply it through an explicit external launch
configuration outside the repository. Document this boundary; do not silently
remove its only working connection or expand this change into an embedded
manager implementation.

## Removal and migration

- Remove `services/inbox/`, inbox registry configuration, inbox startup/shutdown
  wiring, inbox recovery API/MCP tools, and the old `/mcp-judge/` lifecycle
  endpoint. Use the normal role-scoped worker tool path where needed.
- Retire the embedded judge graph and its prompt wiring. Replace the MCP
  middleware's inbox-owned allowance with the run-scoped guard above; retain
  the one-successful-action rule. Move useful review instructions into the
  managed judge assignment and project guidance.
  Remove graph/model dependencies only after checking their remaining users.
- Replace the old root `judge` model configuration with `subagents.judge`.
  Existing HTTP model/provider settings cannot in general be converted into an
  ACP executable. Provide actionable migration guidance and require an explicit
  backend choice instead of silently switching the user's model or provider.
- Migrate through service-owned tooling with a preview and backup. Preserve
  old inbox records as historical artifacts; the new runtime does not maintain
  or process an inbox registry. Resume pending legacy work only after resolving
  it to one current stage/job, and retain ambiguous cases as explicit blocks.
  Existing Success/Fail experiments remain terminal until manually retried.
- For existing MCP files, migrate only recognized Arena-owned entries and
  generated permissions after establishing the external manager connection.
  Preserve other servers, comments, and user settings. Never delete an entire
  mixed client configuration merely because it contains Arena.
- Update template guidance and matching example skills together. Do not change
  example experiment registries, training artifacts, or results.

## Implementation sequence

1. **Models and result contracts:** add `JUDGE`, the judge role, typed review and
   evaluation JSON responses, and durable workflow fields with legacy loading.
   Specify stage transitions and failure semantics in focused service tests.
2. **Managed judge and ACP setup:** add `subagents.judge`, runtime MCP injection
   on new/load, authenticated run/role bindings, capability checks, and job-first
   session setup. Persist and emit start state before the agent can call tools.
3. **Automatic progression:** implement completion handling, idempotent
   successor scheduling, official KPI promotion, retry behavior, and ordered
   startup/reconciliation. Apply a judge's accepted lifecycle intent only after
   matching its validated final result. Preserve evaluator process ownership
   and provenance.
4. **Dashboard and API:** render Draft, Develop, Evaluation, Judge, Success,
   Fail; add judge job activity and parsed results; replace inbox recovery with
   stage retry. Project active judge runs from subagent events and reconcile
   durable per-run allowances for MCP middleware. Backend events move cards
   without browser-driven dispatch. Keep keyboard movement, manual
   restart/cancel, Delete, and concise UI copy.
5. **Migration and removal:** remove the inbox and embedded graph, migrate old
   config/state and Arena-owned repository MCP entries, and update CLI help,
   architecture, root/package `AGENTS.md`, workflow docs, template skills, and
   matching example skills.
6. **Validation and rollout:** use an isolated fixture project to exercise the
   whole pipeline before upgrading a live project. Run the migration preview,
   preserve a rollback snapshot, and verify readiness before resuming work.

The main code areas are `config.py`, `core.py`, `services/experiments/`,
`services/subagents/` and its ACP/evaluation backends, `services/api/` and its
static dashboard modules, `cli/project_setup.py`, and project-template guidance.
Keep simulator semantics and native Inventory Lab evaluation outside Arena.

## Acceptance checks

- A single developer dispatch progresses through Develop, Evaluation, Judge,
  and Success with the browser closed and no manual stage dispatch.
- Review changes produce a bounded developer follow-up; rejection preserves
  the report; infrastructure errors remain blocked in their actual stage.
- A judge turn without valid JSON does not approve anything. A successful
  evaluation job without valid JSON KPIs and matching evidence cannot finish.
- `JobStart` follows persisted `RUNNING` state and precedes agent tool calls.
  The API tracks the matching judge run through permission waits and clears it
  on terminal/superseded state. Missing, duplicate, reordered, and delayed events
  cannot authorize stale calls or clear a newer run.
- MCP middleware permits at most one successful lifecycle intent per judge run,
  across all lifecycle tools. Validation failures can be corrected; concurrent
  calls, idempotent retries, uncertain outcomes, and restarts cannot create a
  second accepted action. Independent runs retain independent allowances.
- Only the authenticated current judge run can act for its bound experiment
  and generation. Tool acceptance does not advance stages or publish KPIs;
  matching final JSON causes exactly one service-owned transition after `DONE`.
  Missing/mismatched intent or final output blocks Judge. Manager permissions
  remain separate, and a new linked judge retry invalidates the old run.
- ACP commentary before the final response and streams without message IDs
  follow the final-message contract; ambiguous concatenated output blocks.
- A completed developer job missing its candidate or report blocks Develop
  with actionable preflight findings and cannot launch Evaluation or Judge.
- Judge receives the exact evaluated candidate, receipt, settings, and
  hash-matching evaluator/protocol source; unavailable required source blocks
  review. Seed leakage, metric tampering, constraint bypasses, and simulator
  exploits produce evidence-backed findings; legitimate optimization can pass.
- Evaluation alone cannot finish Success or publish official leaderboard KPIs.
  Judge approval cannot turn an explicit failed evaluation outcome into Success.
- Evaluator JSON appears as its final chat message and drives the exact official
  experiment metrics after approval. Process logs do not contaminate that message.
- Duplicate/lost events, concurrent retries, and crashes between each durable
  write cannot create duplicate successor jobs or skip a stage.
- Restart reconciliation cannot consume work before dependencies are ready.
  Include a regression for the observed early completion notification race.
- Cancel/restart invalidates stale results, approvals, and pending transitions;
  candidate or evaluator changes require fresh evaluation and review. Changed
  receipts and stale review bindings cannot approve a different result.
- ACP new/load both receive the intended MCP descriptors; unsupported
  capabilities fail clearly; judge native tools remain read-only and its MCP
  catalog exposes scoped intents without immediate manager mutations.
- Project init/update creates no Arena MCP configuration in the project repo;
  migration preserves unrelated settings and external manager connectivity.
- Backend stage updates move cards and show ordinary judge job status, feedback,
  waiting permissions, and retry controls without inbox-specific UI or routes.
- Run focused service, ACP, config, API, CLI, and dashboard tests, then Arena
  lint, type checking, and its package test suite. Document environment-specific
  exclusions. Do not train a real policy for this refactor's test coverage.
