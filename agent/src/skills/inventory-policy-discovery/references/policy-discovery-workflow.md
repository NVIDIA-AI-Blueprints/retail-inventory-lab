# Policy Discovery Workflow

## Seed Experiments And Lineage

Begin every new policy lineage with two reproducible reference experiments
evaluated under the same scenario, seeds, episode count, and evaluator config:

1. Evaluate the config-defined `(s, S)` policy using
   `inventory-lab/examples/ss`. This is the root experiment and economic
   baseline.
2. Copy the simple MLP + PPO policy from `inventory-lab/examples/mlp`, train and
   evaluate it, and record the `(s, S)` experiment as its parent.

After those seeds, discover policy strategies as an evolutionary tree:

1. Select the best or most informative evaluated experiment as the parent.
2. Diagnose a measured failure mode or form a specific policy hypothesis.
3. Create a child experiment with `parent_id` pointing to that policy's
   experiment.
4. Change one coherent strategy, architecture, observation, objective, or
   training idea so the result is attributable.
5. Evaluate the child under the parent's evaluation context.
6. Keep useful branches and select new parents from evidence. Never overwrite
   a parent experiment.

Treat "genetic" as lineage-guided mutation and selection unless an experiment
explicitly studies crossover or a genetic algorithm. The lineage records which
policy produced each descendant; the policy parent provides the shared
evaluation context.

## Evaluation Contract

Track these experiment-level metrics as first-class results:

- `mean_total_cost`: primary objective
- `mean_fill_rate_percentage`: fraction of demand fulfilled
- `mean_service_level_percentage`: fraction of demand-periods without stockout
- `total_cost_std`: consistency across evaluation episodes
- `cvar_95_total_cost`: expensive tail-risk performance

Obtain evaluation context through the parent policy lineage. At minimum it must
identify the scenario/config, evaluation seeds, episode count, and `(s, S)`
baseline result. Compare policies only when that context matches. Compute
percentage cost improvement from the baseline in the API instead of storing it
as an independent experiment metric.

Keep cost decomposition, lost sales, inventory turns, working-capital proxy,
and node/SKU breakdowns in detailed evaluation artifacts rather than promoting
them to first-class experiment fields.

## Development Cycle

The main development cycle is proof of life, then tuning:

```text
workflow proof_of_life {
  check_git_status_and_branch()
  research()
  implement()
  git_commit()
  smoke_test()
  if bad:
    goto implement()
  git_commit()
  full_size_run()
  if worse_than_parent_and_baseline_sS:
    goto implement()
  git_commit()
}

after proof_of_life ()
  tune_hyperparameters_for_quality()
  optionally_tune_gpu_utilization()
}
```

Do not start broad hyperparameter tuning before a candidate policy has passed
smoke tests and shown a credible full-size result against the `(s, S)` baseline.
If a full-size run is worse than `(s, S)`, treat that as a policy-design or
implementation signal first.

Start policy-development work on a feature branch. If the work accidentally
begins on `main`, create the feature branch before continuing and commit the
first coherent checkpoint as soon as it is safe to do so.

Smoke tests and short full-shape launch checks are necessary but not sufficient.
They prove that code wiring, distributed launch, memory shape, and checkpoint
export work. They do not prove that a policy is viable. A candidate reaches
proof of life only after at least one full-scale run at the intended serious
scenario size and a comparison against the `(s, S)` baseline.

## Research

Research can use internet search, papers, `$knowledge`, other local
knowledgebase skills, or direct user input. Do not hard-code one research tool
into the workflow.

When researching, capture:

- the policy idea
- why it may help this supply-chain control problem
- what assumptions it makes about graph structure, action shape, or observability
- what baseline it should beat or illuminate
- the source trail needed for another agent to continue, with direct Markdown
  links to papers, official project pages, or repo-local knowledgebase notes
- the minimum full-size proof-of-life comparison needed against `(s, S)`

When a researched idea becomes an experiment folder, put the source links in
the experiment `README.md` or `POLICY_NOTE.md`. Separate claims supported by
sources from local implementation judgments or hypotheses.

## Implementation

Start from the closest upstream example. For most neural policy experiments,
`inventory-lab/examples/mlp` is the best starting point even if the policy is
not an MLP, because it shows the train/evaluate/bundle/TorchRL shape.

Before file edits, verify the current branch and working-tree state. Create or
switch to a task branch before adding the new experiment files. After the
implementation compiles and imports, commit the code/config/docs checkpoint
before moving to smoke tests.

For a new policy family:

- Build a model factory in `policy/model.py`.
- Put observation-layout deviations in `policy/observations.py` and use the
  same helper from train, evaluate, and bundle export code.
- Build an inference adapter in `policy/policy.py`.
- Save enough context in `policy/bundle.py` to evaluate a trained checkpoint
  without reconstructing hidden training state.
- Keep `train.py` and `evaluate.py` executable as ordinary Python scripts.
- Use `env.graph` for topology-aware models.
- Keep tensors on device in rollout and update hot paths.
- Prefer implementation changes over hyperparameter changes until the policy can
  beat or illuminate the `(s, S)` baseline at serious scale.

For upstream-shaped TorchRL examples, keep the CLI narrow:

```bash
uv run --extra torchrl python src/<experiment_name>/train.py \
  --experiment configs/experiments/<experiment>.yaml \
  --output-dir runs/<experiment_name>/<run_id>
```

```bash
uv run --extra torchrl python src/<experiment_name>/evaluate.py \
  --experiment configs/experiments/<experiment>.yaml \
  --checkpoint runs/<experiment_name>/<run_id>/<policy_bundle>.pt \
  --output-dir artifacts/<experiment_name>_eval
```

## Smoke Test

Before full-size runs or expensive tuning, check for basic progress:

- imports succeed
- configs load
- env construction succeeds
- reset and step work for tiny `num_envs`
- training losses and rewards remain finite
- policy outputs have plausible shape and nontrivial values
- checkpoints or bundles can be saved and loaded
- evaluation runs end-to-end

If any of these fail, return to implementation.

After smoke tests pass, update the experiment README or run notes with the
smoke result and commit that checkpoint. Do not wait until full-size training
to record the working state.

## Full-Size Proof Of Life

After smoke passes, run a serious TS1-scale experiment on appropriate compute.
Use the existing `(s, S)` policy as the first quality gate and the direct parent
as the evolutionary comparison.

Do not downgrade this step to a tiny run, one-update launch check, or short
debug job when deciding whether the policy has proof of life. Those jobs are
valid readiness gates before the expensive run, but proof of life itself needs
at least one full-scale run.

Record at least:

- experiment config and git diff or commit
- compute target and launch command
- checkpoint or bundle path
- mean total cost
- mean fill-rate percentage
- mean service-level percentage
- total-cost standard deviation
- CVaR 95 total cost
- wall time and GPU memory/utilization notes when available
- comparison to the parent and `(s, S)` baseline under the same
  scenario/evaluation setup

If the full-size policy is worse than `(s, S)`, go back to implementation or
research. Do not spend a broad tuning budget trying to rescue a policy that has
not shown proof of life.

## Hyperparameter Tuning

Start only after proof of life. Use upstream training hyperparameters as the
base and tune in stages:

1. Improve evaluation metrics.
2. Preserve or improve robustness across seeds/evaluation episodes.
3. Optionally improve throughput and wall time.

Record config variants clearly under `configs/training/` or a run-specific
artifact path. Multiple config variants are acceptable while the workflow is
being discovered.

Do not mistake prettier PPO diagnostics for a better policy. Use evaluation
quality and business KPIs as the final judge when available.

## GPU Utilization Tuning

GPU utilization tuning is optional and comes after quality is credible. Tune for
hardware:

- `num_envs`
- rollout length
- minibatch size
- update epochs
- model size
- device count
- mixed precision
- logging and checkpoint cadence

Watch GPU memory, utilization, rank balance, rollout/update time split, and
wall-clock time to a comparable evaluation score.
