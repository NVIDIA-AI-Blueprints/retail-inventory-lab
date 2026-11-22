---
name: python-development
description: Implement, review, or refactor Python project code with readable experiment structure, existing API reuse, and behavior-preserving validation. Use for Python code quality, utilities, entry points, and cleanup; pair with the project's domain guidance for numerical, policy, or training changes. Does not manage Arena or cluster execution.
---

# Python Development

Write code that a reader can follow from configuration through training,
policy reload, and evaluation. Optimize for clear code and verified behavior,
not the fewest lines or the most abstractions.

## Project Boundaries

- Use the existing environment: `uv run` for Python, `uv add` for runtime
  dependencies, and `uv add --dev` for development tools. Preserve the lockfile;
  do not update domain libraries as a side effect of cleanup.
- Keep entry points and experiment-specific configuration/training code under
  `src/<experiment>/`. Put code in `src/common/` only when sharing it
  actually makes the project easier to understand. Do not accumulate a second
  framework there.
- A few identical setup lines in two entry points are acceptable. Do not extract
  a tiny helper or create a module solely to eliminate repetition. Conversely,
  share substantial policy implementations and numerical logic used by both
  imitation and PPO.
- Keep configurations in `configs/`, plans in `plans/`, and generated evidence in
  `runs/`. Code should run from the repository root without site-specific paths,
  archive imports, `sys.path` modifications, or scheduler assumptions.
- Inspect the project's installed public APIs before writing infrastructure for
  configuration, simulation, distributed execution, or evaluation. For Inventory
  Lab projects, use its native APIs. Reuse an API only if its behavior fits;
  document a necessary adapter's contract.
  Never modify the installed package to make an example pass.

## Readability and Structure

- Write human-readable Python that follows PEP 8 and the repository's formatting
  and lint configuration. Readability, docstrings, deliberate blank lines, and
  necessary explanatory comments are part of the implementation, not optional
  cleanup after it works.
- Use normal multiline Python. Avoid semicolon-packed statements, compressed
  comprehensions with side effects, and large expressions embedded in returns.
  Name intermediate quantities when they explain the calculation.
- Use descriptive names for configuration, artifacts, and tensor dimensions:
  `candidate_episodes`, `measurement_steps`, `sku_index`. Conventional mathematical
  names are appropriate inside a documented equation.
- Keep CLI parsing/setup in entry points and substantial reusable numerical
  operations in focused modules beside them. Separate evidence validation,
  metric comparison, and persistence when their responsibilities become hard
  to follow. Do not add layers around simple calls.
- Use whitespace to make code easy to scan: four-space indentation, spaces around
  operators and after commas, and blank lines between logical steps. Keep two
  blank lines between top-level definitions and one between methods. Let Ruff
  handle wrapping and spacing; avoid both dense walls of code and a blank line
  after every statement. Use parenthesized multiline expressions instead of
  backslash continuations.
- Keep output field names stable when reorganizing code.
- Raise informative exceptions for invalid configuration, artifacts, and runtime
  invariants. Plain `assert` can disappear under `python -O`; reserve it for
  test checks. Tensor comparison assertions in verification are explicit library
  calls and remain active. Do not add device synchronization to training hot paths
  merely to improve an error message.
- Review the formatted result yourself. A formatter cannot fix poor names,
  tangled responsibilities, misleading comments, or an unnecessary abstraction.

## Functions and Public Interfaces

- Functions and methods are private by default: prefix implementation helpers
  with `_`. Make a function public only when callers outside its module need a
  supported interface, or a framework/protocol requires the name. Keep required
  entry points and overrides compatible with their callers.
- Before renaming an existing function, inspect imports and other callers. Update
  them within the authorized scope; do not break an established public API merely
  to apply the naming convention. Avoid double-underscore name mangling for
  ordinary private helpers.
- Give every function and method a docstring, including private helpers, nested
  functions, constructors, and test functions. A one-line purpose statement is
  sufficient for a simple function. For nontrivial functions, document the
  contract: meaningful arguments, return semantics, side effects, and important
  exceptions. Include tensor shapes, units, device/dtype requirements, mutation,
  or RNG ownership when relevant. Explain intent rather than restating the name
  or annotating obvious syntax; do not repeat types already in the signature.
- Give modules and classes concise docstrings describing their responsibility.
  Keep docstrings accurate when behavior changes. Comments should explain a
  reason, invariant, or surprising choice rather than paraphrase code.
- Keep functions focused on one coherent responsibility. Prefer early returns
  over deep nesting, explicit inputs over hidden global state, and named helpers
  over complicated lambdas. Do not split readable linear code into trivial
  forwarding functions just to shorten it.

## Type Hints and Data Contracts

- Add argument and return type hints wherever possible, including private helpers,
  constructors (`-> None`), and functions returning nothing. Use concrete native
  configuration/result types where available. Annotate local variables when
  inference is ambiguous; avoid repeating obvious inferred types everywhere.
- Avoid `Any` and bare containers. Use parameterized containers, unions, enums,
  `TypedDict` for fixed mapping schemas, or a small `Protocol` when an actual
  interface needs structural typing. Prefer `Mapping` or `Sequence` for inputs
  that do not require mutation, and `object` for unknown values that must be
  checked before use. Do not invent a type framework for a simple mapping.
- At JSON/YAML and other untyped boundaries, validate and narrow values into the
  expected model or schema. Do not disguise uncertain data with `cast`, broad
  `type: ignore`, or misleading annotations. If a third-party API genuinely
  requires `Any`, isolate it at the smallest boundary and explain why.
- Use `torch.Tensor` annotations with documented shapes/dtypes rather than
  pretending ordinary type hints enforce tensor dimensions. Respect the project's
  supported Python version and existing typing conventions.
- Use `None` defaults for optional mutable inputs rather than shared mutable
  default arguments. Catch specific exceptions and retain their context; avoid
  broad exception swallowing or silent fallback behavior.

## Configuration and Numerical Changes

Use the project's domain guidance when reading or changing experiment config.
For Inventory Lab projects with `inventory-policy-development` installed, use
its [configuration reference](../inventory-policy-development/references/configuration.md).
Prefer validated models at
boundaries and explicit overrides; do not silently discard unknown settings.

For a readability refactor, preserve operation order, reduction axes, dtype,
normalization convention, RNG call order, reset/bootstrap semantics, and saved
policy tensor keys. A mathematically equivalent rewrite can change floating-point
results. Keep numerical fixes distinct from readability changes and explain any
intentional behavior change. Do not silently substitute a native implementation
with different statistical or training semantics.

## Finish and Verify

Use the repository's Ruff configuration when Ruff is available in its
development environment:

```bash
uv run --frozen ruff format src
uv run --frozen ruff check src
uv run --frozen ruff format --check src
```

Scope edits to the requested work and preserve existing user changes. For a
narrow edit, these commands can target the edited files. Check the diff for
unintended dependency, configuration, and artifact changes.

Choose verification proportional to the change:

- Simple inline moves or formatting: syntax/import checks and the affected
  command; an unchanged syntax tree can support a formatting-only claim.
- Changes touching training, loading, evaluation, or verification: focused checks
  and the relevant local smoke flow from the experiment README. Exercise both
  valid input and a meaningful rejection path when validation changed.
- Behavior-preserving refactors: compare against saved pre-change data, policy
  state tensors, metrics, or trajectories as applicable. Report exactly what
  matched; do not infer GPU/full-training equivalence from an eight-day CPU run.

Record commands, seeds, simulation days, outcomes, and limitations under a fresh
`runs/` directory when producing experiment evidence. Do not fabricate success,
relabel expected rejection as successful training, or repeatedly broaden tests
once the relevant checks pass. Use the execution context the user requested;
this skill does not require Arena, remote execution, or full retraining.
