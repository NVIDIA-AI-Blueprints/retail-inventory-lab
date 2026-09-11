# Open simulator and configuration review findings

Reviewed September 11, 2026 on `min-sim-changes` at
`fac2b98999b415f501778851e15a54f3dffa3331`. Scope: simulator and configuration
contracts, graph/scenario assembly, and targeted environment/evaluation callers.
The IDs below belong to this review. All three findings remain open; this
document records evidence and repair criteria, not completed implementation.

## ILCR-001 — HIGH — GPU: unresolved CUDA device rejects valid state

**Location:** `inventory-lab/src/sim/state.py:240`, `SimState.zeros`.
Callers include `src/envs/factory.py`, `src/envs/vec_env.py`, and
`src/sim/rollout.py` within `inventory-lab/`.

**Trigger and observed behavior:** A single-process
`RuntimeConfig(device="cuda", num_envs=1)` retains the unqualified device
through launcher resolution and component/environment construction. The
initial-inventory tensor has a concrete device, such as `cuda:0`, but the
state validator compares it directly with `torch.device("cuda")`. These
devices compare unequal, producing:

```text
ValueError: initial_inventory_template must be on the simulator device cuda, got cuda:0
```

**Contract and impact:** `RuntimeConfig` explicitly supports `cuda`.
Scenario-based environment reset and evaluation must accept a template on
the device selected by that setting. Instead, initialization fails before
the first transition. An explicit `cuda:0` works around the defect.

**Validation:** Confirmed on real CUDA outside the sandbox with PyTorch
2.13.0+cu130. A tiny allocation succeeded. The public environment factory
with baseline, one environment, horizon two, seed seven, default action
decoding, and observation time scale two failed at reset with `cuda`;
the identical `cuda:0` case reset and stepped successfully with zero raw
actions. An earlier FakeTensor diagnostic reproduced the same comparison.
The sandbox's lack of CUDA access was a separate execution restriction.

**Minimum repair:** Resolve the execution device to a concrete ordinal
consistently before device validation and allocation, respecting the current
CUDA device and launcher-selected rank. Inspect action-metric-mask device
checks for the same unresolved-device comparison.

**Acceptance:** Add CUDA regressions for public scenario environment reset
and evaluation using both `cuda` and explicit ordinals. Cover an unqualified
device with a nonzero current ordinal when hardware permits. Correctly placed
tensors must pass, and tensors on a different GPU must still be rejected.

## ILCR-002 — MEDIUM — Mathematical: fixed support uses unresolved means

**Location:** `inventory-lab/src/sim/lead_time.py:64`, `_compute_lmax` and
its use in `LeadTimeModule.__init__`.

**Root cause:** With fixed mode and no explicit `clamp_max`, depth uses
every authored group and override mean with Python projection. Actual lead
times instead use resolved edge means narrowed to float32. Superseded defaults
and different projection precision can therefore change implicit support.

**Executed CPU reproductions:**

- On the baseline graph, set every lane-group mean to 1,000 and override
  every edge mean to 1, with fixed/deterministic mode and round projection.
  Every actual delay is 1, but `L_max` is 1,000. At batch 4,096, seven edges
  and ten SKUs, pipeline plus pipeline scratch require 2,293,760,000 bytes
  instead of 2,293,760 bytes. These are calculated tensor-storage sizes;
  no throughput improvement or GPU peak-memory measurement is claimed.
- Set every group mean to `1.49999999`, with no overrides, fixed mode and
  round projection. Execution means become float32 `1.5`, which projects
  to 2, but Python-derived depth is 1, clipping actual delays to 1. Setting
  an otherwise nonbinding explicit `clamp_max=10` produces delays of 2.

**Contract and impact:** The configuration schema defines implicit fixed
depth using the maximum resolved mean, and execution tensors use float32.
The mismatch can allocate excessive pipeline memory and alter arrival timing
at projection boundaries.

**Minimum repair:** Derive implicit fixed support from the resolved float32
edge means using the same projection as actual fixed lead times. Preserve
explicit `clamp_max` authority and the effective lower bound. Keep resolution
at construction time, outside the transition hot path.

**Acceptance:** Add regressions for fully superseded group maxima, unused
groups, partial overrides, and float32 projection boundaries for floor,
round and ceil. Assert both depth and realized delays. Retain explicit-support
and stochastic-support behavior and test CPU/CUDA semantic parity.

## ILCR-003 — MEDIUM — Mathematical: action scaling admits nonfinite state

**Locations:** `inventory-lab/src/config/policy.py:141`,
`ActionConfig.scale_must_be_positive`, and
`inventory-lab/src/envs/actions.py:79`, `decode_actions`.

**Trigger and observed behavior:** `ActionConfig(scale=1e100)` passes
validation because the scale is finite and positive as a Python float.
With zero float32 raw actions, default softplus decoding and scaling produce
infinities. The public baseline vector environment then returns NaN reward
and nonfinite inventory on its first step. This was reproduced on CPU with
one environment, horizon two, seed seven, and observation time scale two.

**Root cause and contract:** The config does not check float32
representability, and decoding checks raw-action finiteness only before
transform/scaling. Invalid decoded quantities reach feasibility arithmetic,
where operations such as infinity times zero create NaNs. Decoding must
provide finite canonical quantities before physical state is mutated.

**Minimum repair:** Reuse `validate_finite_float32` to require an action scale
that remains finite and positive in execution dtype. Also guard decoded
quantities after transformation/scaling/projection: even representable scales
can overflow when multiplied by finite raw outputs. Keep the runtime guard
device-local and reject the action before transition mutation.

**Acceptance:** Cover unrepresentable and underflowing scales, finite-input
multiplication overflow, and ordinary valid decoding. Assert invalid requests
cannot corrupt state. Run CPU checks and existing bounded CUDA invalid-action
subprocess checks so device assertions do not poison later tests.

## Review validation and limits

Evidence below is current for the reviewed product revision. The review made
no simulator/configuration code changes.

- Configuration/core selection: 479 CPU tests passed; 157 GPU cases deselected.
- Transition, buffers, actions, observations, runtime, factory, invariants,
  rollout and trajectory selection: 245 passed, one TorchRL factory case
  skipped because the optional dependency was absent, 155 cases deselected.
- After installing the requested local RL dependencies, TorchRL 0.12.0 and
  TensorDict 0.12.2 imported successfully. The previously skipped factory test
  and `tests/unit/test_torchrl_env.py` all passed: 21 tests, no skips.
- Independent hand transition on baseline E-3/SKU 1001: warehouse inventory
  10, retailer inventory 1, next-period arrivals 2, request 4, lead time 2,
  and demand 5 yield warehouse inventory 6, retailer inventory 0, lost sales
  2, and pipeline quantity 4 in the two-period bucket. Costs are
  `[3, 100, 100, 4, 4.4]`, totaling 211.4, including the SKU shipping override.
  Buffered and unbuffered execution matched within float32 tolerance.
- Existing pipeline/reset, feasibility, warmup, policy-input isolation and
  version-4 fixed-topology replay regressions passed. These passes do not
  cover the open findings above.
- CUDA discovery and a tiny public reset/step ran outside the sandbox and
  confirmed ILCR-001. Broad CUDA profiler/scaling gates were not executed;
  reuse `tests/performance/test_rollout.py` and
  `tests/performance/test_ts1_structure.py` when validating repairs.
- Full training, distributed execution and assistant RunSpec/worker audits
  were outside this focused review. No broader qualification is claimed.

Use `uv` and the repository's test guidance for repairs. If sandboxed CUDA
discovery fails, follow the root `AGENTS.md` instruction to retry discovery
and a tiny allocation with `sandbox_permissions="require_escalated"`.
