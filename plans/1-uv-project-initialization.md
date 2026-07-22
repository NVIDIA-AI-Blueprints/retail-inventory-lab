# uv Project Initialization Plan

## Goal

Update `inventory-agent project init` so every generated repository is a
standalone uv Python project with `inventory-lab` installed from the canonical
remote Git repository.

The command must never discover this checkout's parent uv workspace, register
the generated repository as a workspace member, or install any local directory
as a Python package.

## Target Behavior

- Require `uv` for every initialization. Require Git before modifying a new
  target only when the target does not already contain `.git`, preserving the
  existing no-Git-command behavior for an existing repository.
- Continue accepting only a nonexistent directory, an empty directory, or a
  directory containing only `.git`.
- Keep the existing project directories, VS Code configuration, Git identity
  handling, initial branch, staging, and optional initial commit behavior.
- Add `pyproject.toml`, `uv.lock`, and a project-local `.venv` containing the
  remote `inventory-lab` installation.
- Ignore `.venv/` before dependency installation so it is never staged or
  committed.
- Keep the generated repository as a non-package project. The existing `src/`
  directory is workspace content for policies and experiments, not an
  installable Python package.
- Fail with a concise `ClickException` when uv initialization, resolution, or
  installation fails. Do not create the initial Git commit after a uv failure.

## uv Commands

Run uv with the target repository as its working directory.

Initialize only the project metadata and explicitly prevent parent-workspace
discovery or uv-owned Git initialization:

```bash
uv init --bare --no-workspace --vcs none .
```

Install `inventory-lab` from its remote package subdirectory while explicitly
disabling installation of the current project, workspace members, and local
path dependencies:

```bash
uv add \
  --raw \
  --no-workspace \
  --no-install-project \
  --no-install-workspace \
  --no-install-local \
  "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=inventory-lab"
```

`--raw` keeps the PEP 508 Git requirement directly in `project.dependencies`
instead of creating a `[tool.uv.sources]` entry. The dependency must remain a
direct remote Git requirement. Do not use the
current checkout's `inventory-lab/` directory, a relative path, an absolute
path, an editable dependency, or uv's workspace dependency source.

## Implementation

### 1. Add a narrow uv command boundary

- Resolve `uv` with `shutil.which()` alongside the existing Git discovery.
- Add a package-source constant for the canonical remote `inventory-lab`
  requirement.
- Add a small `_run_uv()` helper beside `_run_git()` that runs argument arrays
  with `cwd=project_root`, captures stdout and stderr, and raises a concise
  `ClickException` using uv's diagnostic.
- Never invoke through a shell and never construct a command string from the
  target path.

### 2. Insert uv into initialization ordering

Use this order:

1. Resolve tools and validate the target directory.
2. Initialize Git when the target does not already contain `.git`.
3. Run standalone, bare `uv init`.
4. Create `.gitignore` containing `.venv/` and materialize the existing project
   skeleton and VS Code files.
5. Run the remote-only `uv add` command and allow it to create `.venv` and
   `uv.lock`.
6. Stage and optionally commit only after every uv operation succeeds.
7. Print the existing next steps, adding a short note that project Python
   commands should run through `uv run`.

Do not make `src/` importable, add a build backend, set `package = true`, or add
local source mappings under `[tool.uv.sources]`.

### 3. Update tests

Extend `agent/tests/test_cli_project.py` with focused subprocess-boundary tests:

- missing uv fails before creating a new project;
- `uv init` receives `--bare`, `--no-workspace`, and `--vcs none`;
- `uv add` receives the canonical Git subdirectory requirement and every
  no-local-install flag;
- neither uv invocation contains the repository's local `inventory-lab/` path;
- the generated `pyproject.toml` describes a non-package project and contains
  no path or workspace source for `inventory-lab`;
- `uv.lock` is created and `inventory-lab` is importable through the generated
  environment;
- `.venv/` remains ignored and absent from the initial commit;
- a uv failure prevents the initial commit and returns the uv diagnostic;
- existing empty-Git-repository behavior remains unchanged apart from the new
  uv project files and environment.

Use a controlled fake uv executable for command-shape and failure tests so the
unit suite does not require network access. Keep one explicitly marked
integration test for real remote resolution only if the repository already has
a supported network-test convention; otherwise validate the real installation
manually outside the default suite.

### 4. Update documentation

Update these user-facing descriptions of project initialization:

- `README.md`
- `docs/agent/getting-started.md`
- `agent/src/skills/operate-inventory-agent/references/cli-and-operations.md`

Document that initialization creates a standalone non-package uv project,
installs `inventory-lab` from Git, and uses `uv run` for project Python commands.

## Validation

Run:

```bash
uv run --directory agent python -m pytest tests/test_cli_project.py -q
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src/cli/project.py
uv run --directory agent python -m pytest -q
```

Finally, run `inventory-agent project init` in a temporary directory outside
this workspace and verify:

```bash
uv run python -c "import inventory_lab"
git status --short
git ls-files .venv
```

The import must succeed, Git must be clean after the initial commit, and
`.venv` must have no tracked files.
