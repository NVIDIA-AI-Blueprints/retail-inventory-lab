# Contributing

All maintained Python, shell, JavaScript (`.js`, `.cjs`, and `.mjs`), and HTML source
files, including tests and `examples/src/`, must start with the two-line SPDX header from
[NVIDIA's Apache2 guidance](https://nvidia.atlassian.net/wiki/spaces/OSS/pages/3205043483/Apache2+License):

```python
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

Use the language's comment syntax (`//` for JavaScript and `<!-- -->` for HTML).
Use the creation year (for example, `2026`) or a range from creation through
the last copyrightable modification (for example, `2026-2028`). Preserve the
first year and extend the range when substantive changes occur; do not update
unchanged files annually. The header check accepts a four-digit year or an
ordered range, including an equal-year range such as `2026-2026`.
The complete license text belongs in `LICENSE`. Keep shell, Python, and Node
shebangs on the first line, before the header. PR CI checks tracked source
files. Imported skill assets in `examples/.agents/` and immutable evidence in
`examples/runs/` are excluded from automated header insertion. Run the check locally with:

```bash
uv run --no-project python .github/scripts/check_source_headers.py
```

The Inventory Simulation and Optimization Blueprint contains two components,
Arena and Inventory Lab. Its `uv` workspace and examples are organized as follows:

- `inventory-arena/` contains Arena services, the stage pipeline, Dashboard, and bundled skills.
- `inventory-lab/` contains the simulator, Gymnasium and TorchRL adapters,
  evaluation utilities, training support, and configuration.
- `examples/` is a separate Python 3.13 project with runnable policy workflows,
  configurations, and curated evidence. Its `uv` environment uses the local
  Inventory Lab checkout.

Keep simulator semantics in `inventory-lab/inventory_lab/sim/`. Assistant code,
environment adapters, policies, and examples should consume those semantics
rather than redefining transitions, costs, rewards, feasibility, demand, lead
times, or KPIs.

## Development Documentation

See [architecture](docs/development/architecture.md), the
[simulator testing guide](inventory-lab/tests/README.md), and
[performance measurement](docs/development/performance.md). Consumer workflows
start in the [documentation index](docs/README.md).

## Set Up the Workspace

From the repository root:

```bash
uv python install 3.11
uv sync --all-extras
```

Create a dedicated branch for one coherent change. Preserve existing worktree
changes and avoid committing generated results, experiment artifacts, caches,
or local secrets.

## Validate Inventory Lab

Run the package checks from the repository root:

```bash
uv run --directory inventory-lab --extra dev python -m ruff check inventory_lab tests scripts
uv run --python 3.11 --directory inventory-lab --extra dev python -m mypy inventory_lab
uv run --directory inventory-lab --extra dev python -m pytest --collect-only -q
uv run --directory inventory-lab --extra dev python -m pytest tests/unit -q
```

Use focused tests while iterating, then run the package-level checks relevant to
the final change. GPU, multi-GPU, performance, and live-service tests require
matching hardware or services and may be expensive.

## Validate Examples

Run from the repository root:

```bash
uv sync --directory examples --frozen
uv run --directory examples --frozen ruff format --check src
uv run --directory examples --frozen ruff check src
uv run --directory examples --frozen python src/s-s/evaluate.py \
  --evaluation configs/evaluation/smoke.yaml \
  --output /tmp/inventory-lab-example-smoke
```

Choose an unused output directory for each evaluation.

## Validate Inventory Agent

Run:

```bash
uv run --directory inventory-arena python -m ruff check inventory_arena tests
uv run --directory inventory-arena python -m mypy inventory_arena
uv run --directory inventory-arena python -m pytest
```

Changes to commands, configuration, frontends, services, subagents, skills, or
operator workflows should include focused tests and documentation updates.

## Validate the Workspace

For changes spanning both projects, run the shared lint command in addition to
the package-specific checks:

```bash
uv run ruff check inventory-lab/inventory_lab inventory-lab/tests inventory-arena/inventory_arena inventory-arena/tests
```

## Submit a Pull Request

### Signing Off Your Work

We require all contributors to sign off on every commit, following
[NVIDIA's DCO guidance](https://nvidia.atlassian.net/wiki/spaces/OSS/pages/3293716536/DCO).
This certifies that the contribution is your original work, or that you have
the right to submit it under the same or a compatible license. Contributions
containing commits without sign-offs will not be accepted.

Use `--signoff` (or `-s`) when committing:

```bash
git commit -s -m "Add cool feature."
```

Git appends a trailer using your configured name and email:

```text
Signed-off-by: Your Name <your@email.com>
```

This is a DCO certification, separate from cryptographic commit signing (`-S`).

The `DCO sign-offs` PR check requires a `Signed-off-by` trailer matching each
commit author's name and email. It checks every commit introduced by the PR,
including merge commits, but excludes existing base history and GitHub's
synthetic test merge. Dependabot-authored commits in Dependabot PRs are exempt;
human-authored commits in those PRs still require sign-offs. Run it locally with:

```bash
uv run --no-project python .github/scripts/check_signoffs.py origin/main HEAD
```

Make `DCO sign-offs` a required status check in the `main` ruleset to block
merges when it fails. This check verifies commit trailers, not the legal truth
of the certification or the final squash commit message.

When squash merging, verify that every PR commit is signed off and preserve
each contributor's existing `Signed-off-by` trailer in the final squash commit
message. Identical trailers only need to appear once. Review the message in
GitHub's squash-merge dialog before confirming; do not assume the generated
message preserves them. Do not add another person's sign-off on their behalf.
`Co-authored-by` trailers and GitHub's Verified badge do not replace DCO sign-offs.

Full text of the [Developer Certificate of Origin](https://developercertificate.org/):

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

### Component Inventory

The Check Component List workflow regenerates `COMPONENTS.md` on every PR to
`main`. Its `Component inventory` check fails if the committed file differs.
To update it, run:

```bash
uv run --no-project python .github/scripts/scan_components.py
```

Commit the resulting `COMPONENTS.md` with your PR. The workflow also uploads
the generated file as the `component-inventory` artifact. Registry metadata
is fetched live, so upstream license changes may require an inventory refresh.
The workflow never commits changes or creates PRs. Keep `Component inventory`
required in the `main` ruleset to block merges with a stale inventory.

### Review Checklist

Before opening a pull request:

1. Confirm the diff contains only the intended change.
2. Run the relevant lint, type, and test commands.
3. Update documentation for public behavior or workflow changes.
4. Describe what changed, why it changed, and which checks passed.
5. Call out any checks that could not run and any remaining risk.

The pull request title and description become durable project history and may
be used for the squashed commit message.
