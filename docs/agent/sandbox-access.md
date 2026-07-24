# Manager Sandbox Access

The manager sandbox should expose only the paths required to operate Inventory
Agent and help the user inside the current project. It should not provide
general read access to the host filesystem.

## Read/Write Access

- The current repository workspace.
  This includes every path below the workspace, including `.venv`.
- The current project's sandbox state directory:
  `~/.inventory-agent/projects/<project-key>/sandbox`.
- DeepAgents conversation history offloaded during context summarization under
  `<sandbox-state>/conversation_history/`.
- DeepAgents large tool results, backed by the current project's sandbox state
  and exposed read/write at `/large_tool_results/`.
- The user's entire `~/.config` directory, when present. It is exposed through
  `XDG_CONFIG_HOME` with read/write access, including any credentials stored
  there.
- Directories explicitly configured under
  `agent.sandbox.read_write_mounts`.

The manager must not write elsewhere under `~/.inventory-agent`. The harness,
not the manager, owns durable configuration, memory, skills, logs, checkpoints,
registries, and other project state.

## Read-Only Access

### Inventory Agent Runtime

- The specific base Python installation named by the workspace
  `.venv/pyvenv.cfg` `home` field, normally under
  `~/.local/share/uv/python/`. Resolve the configured `home` directory and
  mount its parent as the base installation. Do not infer the version from a
  name, mount every uv-managed Python, or execute workspace Python during
  sandbox construction.
- The Inventory Agent profile at `~/.inventory-agent`, including global memory
  and skills.
- The user's `~/.gitconfig`, when present. Git receives its canonical path
  through `GIT_CONFIG_GLOBAL` because the sandbox uses an isolated `HOME`.
- The exact installed Inventory Agent skills directory. The manager needs the
  skill content, not access to the Inventory Agent CLI or its complete Python
  environment.
- Directories explicitly configured under
  `agent.sandbox.read_only_mounts`.

### macOS Runtime

- `/bin`
- `/usr/bin`
- `/usr/lib`
- `/usr/share/terminfo` for interactive terminal capabilities.
- `/System/Library`
- `/Library/Developer/CommandLineTools`, when using Apple Git.
- `/private/etc` for required system configuration and certificates.
- `/opt/homebrew`, when using Homebrew-installed tools such as `uv`, `rg`, or
  `gh`.

### Linux Runtime

- `/usr`.
- `/bin`, `/sbin`, `/lib`, and `/lib64` when they are real directories;
  recreate them as compatibility links when they are merged into `/usr`.
- `/usr/local/bin` and `/usr/local/lib`, only when required tools are installed
  there.
- `/etc` for required system configuration, name resolution, and certificates.
- `/proc` and `/dev` through the sandbox runtime's controlled pseudo-filesystem
  mounts.

Parent-directory metadata may need to be visible so these exact paths can be
resolved. That does not require exposing the contents of their parent trees.

## Paths That Should Remain Inaccessible

- The user's home directory as a whole.
- `~/src` and sibling repositories.
- Documents, Downloads, Desktop, and unrelated project directories.
- SSH keys and credential stores outside the explicitly permitted
  `~/.config`.
- State directories belonging to other Inventory Agent projects.
- Any path not required above or explicitly configured as an additional mount.

## Required Hardening

- Pass an explicit shell-environment allowlist instead of all of `os.environ`.
- Keep `~/.inventory-agent` read-only to the manager. The harness retains
  ownership of durable writes; only isolated sandbox scratch directories below
  the current project state are writable during command execution.
- Keep configured read-only and read/write mounts validated as existing
  directories with `~` expanded before sandbox construction.
- Require `.venv/pyvenv.cfg` to contain a `home` value that resolves to an
  existing directory before mounting its parent as the read-only base Python
  installation.
- Add equivalent Seatbelt and bubblewrap tests proving the workspace remains
  usable while sibling repositories and unrelated home-directory paths are
  denied.
