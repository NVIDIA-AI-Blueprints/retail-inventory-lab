# Generic Registry Refactor Plan

## Goal

Replace `ExperimentRegistry` and `SubagentRegistry` with one diskcache-backed,
generically typed `Registry[RecordT]`. Keep persistence generic and keep all
experiment and subagent behavior in their owning services.

Do this as a separate cleanup after the current experiment-service work lands.

## Design Contract

Add one internal registry implementation, preferably
`agent/src/utilities/registry.py`:

```python
RecordT = TypeVar("RecordT", bound=BaseModel)


class Registry(Generic[RecordT]):
    def __init__(
        self,
        path: Path | str,
        *,
        record_type: type[RecordT],
        key: Callable[[RecordT], str],
    ) -> None: ...

    def get(self, record_id: str) -> RecordT | None: ...
    def save(self, record: RecordT) -> None: ...
    def list_all(self) -> list[RecordT]: ...
```

The constructor receives the concrete Pydantic model type for deserialization
and a key function because experiments use `id` while subagent jobs use
`run_id`. `list_all()` sorts by the extracted key so persisted reads remain
stable.

The registry must remain a persistence adapter only:

- serialize records with `model_dump(mode="json")`;
- deserialize with `record_type.model_validate()`;
- preserve the existing diskcache paths and payload shapes;
- perform no lifecycle transitions, filtering, event publication, backend
  interaction, or artifact management;
- remain internal rather than being exported as an assistant capability.

## Implementation

### 1. Add and test the generic registry

- Implement `Registry[RecordT]` over `diskcache.Index`.
- Keep the unavoidable untyped diskcache boundary narrowly annotated.
- Test save/get round trips for both `Experiment` and `SubagentJob`.
- Test a missing key returns `None`.
- Test stable `list_all()` ordering using each record's configured key.
- Verify reopening a registry at the same path restores typed models.

### 2. Migrate the experiment service

- Construct `Registry[Experiment]` with `Experiment` and `lambda item: item.id`.
- Preserve the service-owned creation, lifecycle validation, job links,
  artifact updates, and event publication.
- Delete `experiments/registry.py`.
- Keep `ExperimentRegistry` absent from `experiments.__init__`.
- Update tests to exercise generic persistence separately and experiment
  behavior through `ExperimentService`.

### 3. Move subagent behavior into the service

Before deleting `SubagentRegistry`, move its domain methods into
`SubagentService`:

- construct and save new `SubagentJob` records during dispatch;
- own running, submission-started, finished, failed, interrupted, continued,
  and cancelled lifecycle mutations;
- move turn-state-to-job-status mapping into the service lifecycle path;
- implement alive-job and per-subagent filtering over `Registry.list_all()`;
- replace `__getitem__` calls with a service helper that raises `KeyError` for a
  missing run ID.

Keep the existing thread-dispatch locks, terminal-state guards, lifecycle event
ordering, runner callbacks, and reconciler callbacks unchanged. The runner and
reconciler must continue to request mutations through `SubagentService`; they
must not receive the generic registry.

### 4. Migrate subagent persistence

- Construct `Registry[SubagentJob]` with `SubagentJob` and
  `lambda item: item.run_id`.
- Delete `subagents/registry.py`.
- Stop exporting `SubagentRegistry` from `subagents.__init__`.
- Replace registry-focused lifecycle tests with service-level tests.
- Retain focused generic-registry tests for serialization and ordering.

### 5. Verify compatibility and boundaries

- Open existing experiment and subagent stores with the new generic registry
  and confirm records deserialize without migration.
- Confirm no runtime code outside an owning service calls `Registry.save()`.
- Confirm middleware, frontends, runner, and reconciler use service APIs or
  service-owned callbacks only.
- Update architecture prose only if it names either concrete registry class;
  the conceptual Experiment Registry and Sub Agent Registry boxes remain valid.

## Validation

- Run generic-registry, experiment-service, subagent-service, middleware,
  runner, reconciler, and core tests.
- Run the complete agent test suite.
- Run Ruff and focused Mypy for all changed modules.
- Run full Mypy and report unrelated existing failures separately.
- Run `git diff --check`.
- Restart against copied existing stores and verify record counts and key fields
  before and after startup reconciliation.

## Risks

- Moving subagent mutations can change event timing or terminal-state guards if
  done mechanically; preserve `_update_lifecycle` as the single mutation path.
- Read-modify-save operations are not made atomic by this refactor. Do not
  remove existing dispatch locks or imply stronger concurrency guarantees.
- Changing storage paths, cache keys, or serialized payloads would turn this
  cleanup into a data migration; keep all three stable.
- Generic typing must not erase the concrete return type. Mypy should infer
  `Experiment` from `Registry[Experiment]` and `SubagentJob` from
  `Registry[SubagentJob]` without casts at service call sites.

## Completion Checklist

- [ ] One `Registry[RecordT]` implementation backs both record types.
- [ ] Registry methods are limited to `get`, `save`, and `list_all`.
- [ ] Existing stores reopen without migration.
- [ ] Experiment mutations remain owned by `ExperimentService`.
- [ ] Subagent mutations are owned by `SubagentService`.
- [ ] Runner and reconciler mutate through service callbacks only.
- [ ] Concrete registry classes and package exports are removed.
- [ ] Tests cover both generic persistence and service behavior.
- [ ] Full agent tests, Ruff, focused Mypy, and diff checks pass.
