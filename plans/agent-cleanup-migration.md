# Agent Cleanup Migration Plan

## Context

Apply this cleanup to `agent/resumable-subagent-jobs`, which contains the current
assistant architecture, resumable subagent jobs, and ACP manager wakeup behavior.
Local `main` now matches `origin/main` at `99b5ef3`; do not use it as the cleanup
base and do not replay the old cleanup worktree wholesale.

Preserve the committed assistant-before-workspace `AGENTS.md` loading order and
all assistant behavior added after `99b5ef3`. Re-evaluate every proposed removal
against current code, callers, tests, documentation, and runtime ownership.

## Required Behavior

- Keep the built-in terminal TUI.
- Keep strict validation of the full `model`, `agent`, and `subagents` schema.
- Keep resumable subagent jobs, ACP wakeup, event routing, assistant middleware,
  experiment services, and current orchestration behavior.
- Keep the long-lived checkpointer connection owned by the agent graph.
- Use supported LangGraph saver APIs rather than direct checkpoint-table SQL.

## Execution Plan

### 1. Establish a baseline

- Confirm a clean `agent/resumable-subagent-jobs` worktree.
- Read root and `agent/` `AGENTS.md` guidance.
- Inventory agent builders, CLI entrypoints, configuration paths, checkpointer
  operations, tests, and documentation.
- Rank `agent/**` Python files by line count and review the longest first.
- Record baseline test, Ruff, Mypy, and Pyright results.

### 2. Audit proposed cleanups

For each cleanup, search current code, callers, tests, documentation, and
entrypoints. Classify it as applicable, obsolete, or unsafe before editing.
Apply and validate one behavioral change at a time.

### 3. Keep one asynchronous agent builder

- Use one canonical `async def build_agent()`.
- Remove any speculative synchronous wrapper with no real caller.
- Preserve asynchronous checkpointer, MCP, subagent, and service initialization.
- Update all callers and tests together.

Expected stale-branch reduction: 7 production lines and 19 total lines.

### 4. Centralize short-lived checkpointer connections

- Add a private async context manager for short-lived checkpointer operations.
- Close those connections in one place.
- Do not apply this lifecycle to the graph-owned long-lived checkpointer.

Expected stale-branch impact: 2 net production lines added.

### 5. Remove checkpoint-session forking

- Remove the `session fork` command and backend helper if still present.
- Remove direct SQL against LangGraph `checkpoints` and `writes` tables.
- Use supported saver APIs for checkpoint access.
- Remove associated tests and documentation.

Expected stale-branch reduction: 70 production lines and 76 total lines.

### 6. Remove checkpoint-session pruning

- Remove custom `session prune` behavior if still present.
- Retain useful supported session listing and explicit deletion.
- Prefer ACPx lifecycle features for client-owned ACP sessions.

Expected stale-branch reduction: 41 production lines and 63 total lines.

### 7. Keep thread selection with its owning command

- Do not place `--thread-id` on the root CLI solely for unrelated entrypoints.
- Keep TUI resume explicit through `session open THREAD_ID`.
- Keep ACP binding on `acp --thread-id THREAD_ID` if current ACP behavior still
  supports it.
- Verify compatibility with inactive-session wakeup before changing this area.

Expected stale-branch reduction: 11 production lines.

### 8. Simplify path configuration

- Use `AGENT_ROOT` for checkpoints and chat history.
- Default it to `~/.inventory-lab-assistant`.
- Retain `AGENT_CONFIG` and `AGENT_ENV_FILE` for independent configuration and
  secret selection.
- Remove `AGENT_CHECKPOINTS_DB` and `AGENT_CHAT_HISTORY` only if no demonstrated
  operational requirement remains.

Expected stale-branch reduction: 17 production lines and 20 total lines.

### 9. Remove unused YAML writing

- Remove `to_yaml_file()` if no CLI, migration, management workflow, or external
  contract writes assistant configuration.
- Preserve strict YAML loading and validation.
- Remove serialization-only tests when the method is removed.

Expected stale-branch reduction: 12 production lines and 23 total lines.

### 10. Update documentation

- Maintain one authoritative assistant configuration reference.
- Document `AGENT_ROOT`, `AGENT_CONFIG`, and `AGENT_ENV_FILE`.
- Document checkpoint and chat-history locations under `AGENT_ROOT`.
- Generate the YAML field reference from the current Pydantic schema, including
  `model`, `agent`, and `subagents`.
- Update README, ACPx, and editor examples to use
  `~/.inventory-lab-assistant`.
- Remove commands for deleted features.

### 11. Validate and review

- Run focused tests after each cleanup.
- Run the complete agent test suite.
- Run Ruff, Mypy, and Pyright.
- Smoke-test ACPx startup using the real assistant configuration.
- Smoke-test built-in TUI startup and saved-thread resume.
- Review the final diff for accidental removal of post-`99b5ef3` behavior.
- Report exact production, test, documentation, and total line changes for each
  cleanup and overall.

## Completion Checklist

- [ ] Complete agent tests pass.
- [ ] Ruff passes.
- [ ] Mypy passes.
- [ ] Pyright reports no unexpected issues.
- [ ] No direct SQL manipulates LangGraph checkpoint tables.
- [ ] No stale fork or prune commands remain in code or documentation.
- [ ] ACPx initializes with the full assistant configuration.
- [ ] Built-in TUI starts and resumes a saved thread.
- [ ] Resumable subagent jobs and inactive ACP wakeup still work.
- [ ] Configuration documentation matches the current Pydantic schema.
- [ ] Final production and total net line changes are reported.
