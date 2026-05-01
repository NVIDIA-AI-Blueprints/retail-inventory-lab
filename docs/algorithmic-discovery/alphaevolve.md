# AlphaEvolve Distillation

Source: "AlphaEvolve: A coding agent for scientific and algorithmic discovery"
(arXiv:2506.13131v1).

## Core Takeaway

AlphaEvolve shows that LLMs become much more useful for discovery when they
propose executable code changes inside an evolutionary loop, and every candidate
is judged by automatic evaluators. The important unit is not a chat answer; it is
`candidate -> run -> metrics -> database -> next candidate`.

For this repo, treat the GPU simulator as the evaluator-backed source of truth.
Discovery should search over policies, heuristics, hyperparameters, experiment
configs, and analysis code while preserving the simulator contract unless a
human explicitly opens a simulator-design phase.

## Findings To Reuse

- Automated evaluation is the gate. AlphaEvolve works where candidates can be
  scored by code, not by subjective review. In `inventory-lab`, that means
  seeded rollouts, baseline comparisons, KPI metrics, throughput, and invariant
  tests.
- Evolution beats repeated sampling. Keep a database of candidates and scores,
  then prompt from both top performers and diverse alternatives. Do not ask an
  LLM for one "best" policy and stop.
- Context matters, but it must be curated. Prompts should carry the MDP framing,
  tensor shapes, simulator invariants, scenario dimensions, current best
  candidates, and failure summaries. Avoid dumping long papers or raw logs.
- Full-file or multi-block evolution is useful when components interact.
  AlphaEvolve improved results by changing coordinated pieces such as optimizer,
  initialization, loss terms, schedules, and hyperparameter ranges together.
- Multi-objective scoring improves search diversity. Even if one metric is the
  deployment target, auxiliary metrics can expose different useful structures.
- Cascaded evaluation saves compute. Run cheap filters first, then expensive GPU
  experiments only for candidates that pass.
- Parallel evaluators matter. Optimize discovery throughput, not just latency of
  one candidate. Many modest candidates plus strong filtering can outperform a
  small number of expensive proposals.
- Human expertise still defines the problem. The paper's successful applications
  relied on humans choosing the representation, evaluator, constraints, and
  deployment checks.

## Repo-Specific Discovery Loop

1. Define the evolvable surface.
   Good surfaces: policy architecture, `(s, S)` calibration, reward shaping
   outside the simulator contract, PPO hyperparameters, sweep spaces, heuristic
   search over configs, and post-hoc analysis.
   Avoid: changing transition order, action semantics, cost definitions, graph
   schema, or CPU/GPU placement rules without a normal simulator change plan.

2. Define `evaluate(candidate) -> dict[str, float]`.
   Prefer maximized metrics such as:
   - `neg_total_cost`
   - `fill_rate`
   - `service_level`
   - `neg_cvar_cost`
   - `inventory_turns`
   - `throughput_steps_per_sec`
   - `simplicity_score` or `neg_complexity`

   Treat correctness as hard constraints: invariant failures, config validation
   failures, NaNs, CPU hot-path regressions, and seeded baseline regressions
   should discard the candidate rather than merely reduce its score.

3. Use an evaluation cascade.
   Suggested order:
   - static checks and config validation
   - unit/property tests for touched behavior
   - tiny seeded rollout on `baseline_structure`
   - batched `(s, S)` and candidate-policy smoke rollout
   - scaled scenario smoke on `test_structure_1` or `test_structure_2`
   - full training/evaluation run only for finalists

4. Store every candidate with enough provenance.
   Save code/config diff, prompt summary, metrics, seeds, scenario, hardware,
   git SHA, runtime, failure mode, and artifact paths. Sample future prompts
   from elites, diverse near-misses, and instructive failures.

5. Keep prompts compact and operational.
   Include:
   - objective and hard constraints
   - MDP elements and simulator invariants relevant to the surface
   - exact files or config keys allowed to change
   - current best metrics and failure patterns
   - request for small coherent diffs, not broad rewrites

6. Promote only interpretable, reproducible wins.
   Before merging a discovered candidate, rerun with fixed seeds, compare against
   `(s, S)` and current NN baselines, inspect KPI decomposition, verify no hidden
   CPU synchronization, and document why the result is plausible.

## Practical Defaults

- Start with simple candidate representations. Evolve config values or small
  policy/search functions before allowing broad code edits.
- Use multiple seeds early; use larger `num_envs` and longer horizons later.
- Penalize complexity when two candidates have similar KPI performance.
- Prefer candidates that improve several scenarios, not just one seed or one
  topology.
- Use `NVIDIA Nemotron 3 Super 120B-A12B BF16` as the target LLM for
  discovery-agent proposal, mutation, critique, and promotion-drafting steps
  when available through the configured NVIDIA/NIM profile.
- Keep generated code behind normal tests and review. The LLM proposes; the
  simulator, tests, and human reviewer decide.

## Warning Signs

- The evaluator rewards a proxy that can be gamed while business KPIs worsen.
- Candidates pass one seed but collapse under seed sweeps.
- Improvements come from changing simulator semantics instead of control logic.
- Prompt context grows with raw logs instead of distilled lessons.
- A policy improves cost by exploiting lost-sales, service-level, or capacity
  accounting bugs.
- GPU rollout throughput drops because candidate code adds Python loops,
  `.cpu()`, `.numpy()`, `.item()`, or per-step allocations.
