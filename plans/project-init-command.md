# Project Init Command Plan

## Goal

Add `inventory-agent project init [DIRECTORY]` to prepare a directory for
Inventory Agent. The command initializes Git when needed and creates an empty
project skill source at `.agents/skills/`.

The command is project bootstrap only. It does not create global configuration,
secrets, starter skills, commits, branches, or assistant runtime state.

## Command Behavior

- Default `DIRECTORY` to the current working directory.
- Expand and resolve the requested path, creating the directory when it does
  not exist.
- If the path is already inside a Git worktree, use that worktree's top-level
  directory. Do not create a nested repository.
- Otherwise run `git init` for the requested directory and report Git failures
  as concise Click errors without a traceback.
- Create `<git-root>/.agents/skills/` with parents as needed.
- Leave the skills directory empty; do not add a placeholder, example skill,
  or generated `SKILL.md`.
- Be idempotent. Re-running the command must preserve repository contents and
  existing skills and return success.
- Print the resolved project root and skills path so the user can see what was
  initialized.

The existing manager bootstrap already loads `<repository>/.agents/skills`
after bundled and user-level skills, so no new skill-loading path or precedence
rule is required.

## Implementation

### 1. Add the project command group

- Add a focused `agent/src/cli/project.py` module containing the `project`
  Click group and `init` command.
- Register the group with the top-level CLI in `agent/src/cli/runtime.py`.
- Keep the command independent of `CliContext.prepare_runtime()` and
  application bootstrap so it works before model configuration and secrets
  exist.
- Keep filesystem and Git initialization in this CLI-owned module; do not add a
  service or generic operations helper for a one-command responsibility.

### 2. Resolve Git ownership safely

- Query `git -C <directory> rev-parse --show-toplevel` after ensuring the
  requested directory exists.
- When the query succeeds, normalize its output and use that existing root.
- When it reports that the directory is not in a worktree, run `git init` for
  the requested directory and use that directory as the root.
- Distinguish an expected "not a repository" result from missing Git,
  permission errors, and other execution failures; surface the latter without
  continuing to create project files.
- Invoke Git with argument lists and captured output. Do not use a shell.

### 3. Create the project skill source

- Create `.agents/skills/` beneath the resolved Git root with
  `parents=True, exist_ok=True`.
- Do not overwrite, remove, or seed anything when `.agents/skills/` already
  exists.
- If `.agents/skills` exists as a non-directory, fail clearly and leave it
  untouched.
- Do not add `.gitkeep`: Git does not track empty directories, and running the
  initializer is the operation that materializes this local writable source.

### 4. Document the workflow

- Add the command to the CLI command table in the bundled operations skill.
- Update getting-started guidance to run `inventory-agent project init` from
  the workspace before launching the assistant.
- State that project skills belong in `.agents/skills/<skill-name>/` and that
  initialization does not create a starter skill or commit.

### 5. Test the command

Add focused CLI tests covering:

- initialization of a new directory creates a Git repository and an empty
  `.agents/skills/` directory;
- the current directory is used when `DIRECTORY` is omitted;
- invocation from a subdirectory of an existing worktree uses the top-level
  root and does not create a nested `.git` directory;
- repeated initialization preserves existing files and skills;
- a non-directory at `.agents/skills` produces a clear failure;
- Git execution failures produce a non-zero exit without a traceback;
- invalid or missing assistant configuration does not block the command.

Use temporary real Git repositories for path and idempotence behavior. Mock
only failure modes that are impractical to produce portably.

## Non-Goals

- Generating `AGENTS.md`, `.gitignore`, README files, starter skills, or other
  project scaffolding.
- Running `git add`, creating an initial commit, selecting a branch name, or
  configuring remotes.
- Initializing `$AGENT_ROOT`, user-level skills, model configuration, secrets,
  experiment state, or subagent state.
- Changing skill precedence or loading skills from non-Git directories.
- Supporting nested Git repositories.

## Validation

Run from the repository root:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest tests/test_cli.py -q
uv run --project agent inventory-agent project init --help
git diff --check
```

Run the full agent test suite after the focused checks pass.

## Completion Checklist

- [ ] `inventory-agent project init [DIRECTORY]` works without runtime config.
- [ ] New projects receive Git metadata and an empty `.agents/skills/`.
- [ ] Existing worktrees are reused without nested Git initialization.
- [ ] Re-running the command is safe and preserves existing project content.
- [ ] Git and filesystem failures are concise and non-destructive.
- [ ] CLI and getting-started documentation describe the new workflow.
- [ ] Focused tests, full tests, Ruff, Mypy, help smoke test, and diff checks pass.
