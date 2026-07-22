# P0 Manager Agent Cleanup Plan

## Goal

Simplify the manager into the user's conversational control surface for the
automated experiment pipeline. The manager should primarily:

- brainstorm and turn ideas into experiment plans;
- create an experiment and start its pipeline once;
- explain persisted state, results, and current activity;
- help the user diagnose blocked work and coordinate recovery;
- delegate technical investigation and fixes to the appropriate worker.

The judge and owning services should drive research, development, evaluation,
and subsequent lifecycle actions after the pipeline starts. The manager should
not manually orchestrate every stage, dispatch several roles at once, poll
background jobs, or perform developer work itself.

## 1. Rewrite the Manager Contract

Replace the current system prompt with a shorter prompt organized around four
responsibilities:

1. **Plan:** brainstorm with the user, clarify the hypothesis and evidence
   needed, and create or update a concise experiment plan.
2. **Start:** make one pipeline-start call after the experiment is ready.
3. **Observe:** answer explicit status and result questions from persisted
   state; otherwise let runtime events and the judge advance work.
4. **Recover:** explain blocks, help the user repair the cause, delegate
   technical diagnosis when needed, and resume the blocked judge item only
   after the cause is addressed.

Remove stale language saying the manager should inspect every completion and
decide the next experiment step. State directly that:

- the judge evaluates completed jobs and chooses subsequent actions;
- service-owned automation applies those actions;
- research, development, code inspection, testing, cluster work, and other
  technical execution belong to external workers;
- dispatch is fire-and-forget and the manager returns control after starting
  work;
- the manager never advances from failed or non-substantive evidence.

Keep only essential safety and ownership rules in the system prompt. Move
detailed operational procedures into the skills that own them.

## 2. Replace Role-Specific Dispatch with Pipeline Start

Replace the manager's research/development dispatch choices with one operation,
preferably `start_experiment_pipeline(experiment_id)`.

The experiment service should determine the single eligible next action from
persisted experiment state:

- reject terminal, blocked, or already-active experiments with a corrective
  typed result;
- start only the first eligible stage;
- never schedule research and development together;
- return a concise receipt containing the experiment, job, and selected role;
- leave every later dispatch to judge decisions and service automation.

Keep role-specific dispatch operations internally for judge action application
and service tests, but remove them from the manager's tool surface. Review
continuation tools separately: interrupted-job recovery may remain explicit,
while ordinary pipeline continuation should not be a manager choice.

## 3. Reassign Skills by Role

Inventory every bundled and workspace skill against the simplified role
boundaries. Do not load a skill into the manager merely because downstream work
may need it.

Expected direction:

- **Manager:** experiment planning, Inventory Agent operation, status
  explanation, and blocked-work recovery.
- **Developer:** inventory-policy development, repository diagnosis,
  implementation, validation, Slurm/SSH execution, and experiment artifact
  production.
- **Researcher:** self-contained research prompts; no repository paths or
  assumptions about local skills.
- **Judge:** read-only experiment interpretation and action selection, with the
  minimal policy/evidence guidance needed to assess outputs.

Likely move `inventory-policy-development` and `run-slurm-cluster` out of the
manager's loaded skill set and make them available to the developer. Decide
whether `sequential-decision-analytics` supports manager brainstorming,
developer implementation, or both; if both, split its concise planning guidance
from its technical corpus workflow instead of duplicating the whole skill.

Implement role-specific skill-source configuration or task-time skill guidance
rather than relying on one shared manager skill list. Verify that external ACP
developers can actually resolve every skill assigned to them from their launch
workspace.

## 4. Enforce Manager Folder Permissions in the Backend

Replace the manager's repository-wide `LocalShellBackend` access with a
role-specific backend policy that matches its simplified responsibilities.
Prompt instructions are not a permission boundary.

The current backend is rooted at the entire repository, uses non-virtual paths,
inherits the process environment, and exposes general filesystem/shell
capabilities. The target manager should not be able to inspect or mutate
developer-owned source merely because the model chooses to ignore delegation
guidance.

Define the smallest required access after the skill reassignment is complete:

- allow reads of manager-owned instructions, manager skills, and experiment
  plans needed for brainstorming;
- allow writes only to the configured plans directory in the first version;
- route experiment state, results, jobs, and reports through owning service
  tools instead of direct registry or artifact access;
- remove general shell execution from the manager tool surface;
- do not inherit arbitrary environment variables into manager-executable
  backend operations;
- give developer subagents their separately configured workspace permissions;
  do not reuse the manager restriction as the developer sandbox policy.

Implement permissions in the backend boundary, using canonical resolved paths
and explicit read/write roots. Reject absolute-path escape, `..` traversal,
symlink escape, alternate relative spellings, and writes through a permitted
parent to a disallowed target. Keep the repository/session root derived from
the validated ACP session context rather than process `cwd` or `PWD`.

If manager-authored durable skills or `AGENTS.md` updates remain valuable, add
a narrow service/tool for those mutations or explicitly grant their exact
directories after review. Do not retain repository-wide writes merely to
preserve speculative self-improvement behavior.

Add tests proving allowed plan reads/writes succeed while source reads, source
writes, registry access, secret-file access, shell execution, traversal, and
symlink escapes fail with stable permission errors.

## 5. Trial a 120B Manager Model

Run the simplified manager with a configurable 120B-class model while keeping
the judge and subagent models fixed. The hypothesis is that a smaller manager
will follow the narrow control-plane role more consistently and be less
inclined to invent extra work or over-dispatch.

Compare the current manager model and the 120B candidate on the same scripted
scenarios:

- brainstorm and plan without prematurely dispatching;
- start exactly one pipeline job;
- return immediately without polling;
- explain running and judging state without mutating it;
- diagnose a block and resume only after recovery;
- delegate a code failure rather than inspecting or fixing it directly;
- avoid dispatching multiple agents or advancing from failed evidence.

Record tool-call count, duplicate calls, unauthorized actions, prompt latency,
task success, and qualitative user friction. Select the smaller model only if it
preserves planning quality while reducing orchestration ambition. Keep the
model choice in existing validated configuration; do not hardcode a provider or
model name into agent construction.

## 6. Make the Polling Guard Evidence-Driven

Do not build the polling guard initially. First test the combined effect of:

- the narrowed system prompt;
- the single pipeline-start tool;
- the reduced manager skill/tool surface;
- the 120B model trial;
- existing asynchronous dispatch receipts and runtime events.

Add a guard only if smoke tests still show repeated status reads after dispatch
or repeated reads within one explicit status request. If required, implement a
small manager-only middleware that:

- allows one bounded status snapshot on a fresh user turn;
- suppresses repeated reads of the same running target in that turn;
- blocks status polling after a successful pipeline start;
- does not affect service-owned monitoring, reconciliation, cancellation, or
  later user turns;
- returns a structured explanation without invoking the underlying read.

Avoid building a general polling framework unless observed behavior requires
it.

## 7. Tests and Documentation

Add focused contract tests proving:

- the manager exposes one pipeline-start operation and no role-selection tools;
- one start call schedules exactly one eligible job;
- active, blocked, and terminal experiments cannot be double-started;
- the judge can still dispatch role-specific follow-up work;
- manager guidance names the simplified responsibilities and service/judge
  ownership;
- manager skill sources exclude developer-only skills;
- developer launches can resolve their assigned skills;
- the manager backend permits only its reviewed read/write roots and exposes no
  general shell execution;
- traversal and symlink escapes cannot cross the manager backend boundary;
- scripted model trials capture tool calls and reveal polling or over-dispatch;
- a polling guard, if added, is justified by a failing behavioral test first.

Update the architecture and operating documentation to describe the manager as
the conversational planner/start/recovery surface, not the experiment workflow
engine.

## Validation

Run focused manager, middleware, experiment-service, judge-inbox, ACP, and
configuration tests, followed by the full Agent suite. Complete at least one
hands-off smoke experiment using the 120B candidate and one blocked-recovery
smoke where a repaired stage is retried rather than skipped.

## Non-Goals

- Moving judge decisions back into the manager.
- Removing explicit user-facing status inspection or cancellation.
- Changing simulator semantics or evaluation requirements.
- Building a general service bus or durable subagent daemon.
- Hardcoding the 120B model before the behavioral comparison is complete.
