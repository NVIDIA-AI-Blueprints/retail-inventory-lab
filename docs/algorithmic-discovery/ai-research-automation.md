# AI Research Automation Distillation

Source: "Towards end-to-end automation of AI research"
(Nature, 2026; DOI: 10.1038/s41586-026-10265-5).

## Core Takeaway

The paper presents The AI Scientist, an agentic system that runs a full
machine-learning research loop: idea generation, novelty checking, experiment
implementation, plotting, manuscript writing, and automated peer review. Its
most useful lesson for this repo is not "let agents publish papers"; it is that
research automation works better when open-ended search is structured into
explicit stages with logs, artifacts, reviewers, replication, and ablation.

For `inventory-lab`, use this pattern to automate experiment discovery around
the simulator/RL stack while keeping humans responsible for problem choice,
simulator semantics, scientific claims, and final promotion.

## Findings To Reuse

- Split discovery into stages. The template-free system uses: preliminary
  viability, hyperparameter tuning, main research execution, and ablation
  studies. Each stage has explicit stopping criteria and passes its best
  checkpoint to the next stage.
- Use tree search over experiments. Each node contains a plan, code, metrics,
  plots, runtime, critique, status, and artifacts. Expand promising working
  nodes and sometimes buggy nodes to repair useful ideas.
- Keep an experimental journal. After every run, summarize what happened, what
  failed, what metrics moved, and what the next step should test.
- Treat plots as evaluable artifacts. The paper uses VLM feedback to catch bad
  labels, misleading visualizations, and caption/figure mismatches. In this repo,
  the equivalent is KPI plot sanity plus metric-table consistency.
- Add specialized node types. Hyperparameter, ablation, replication, and
  aggregation nodes make the search more scientific than a single best-run loop.
- Automated reviewers can be useful filters, but not final authorities. The
  reviewer in the paper approximates human acceptance decisions, yet the authors
  still relied on human checks for implementation correctness and scientific
  quality.
- More test-time compute improved generated-paper quality, and better base
  models improved system quality. Budgeted search depth is a real design
  parameter, not just overhead.
- Major risks remain: naive ideas, implementation errors, weak rigor,
  hallucinated citations, review-system overload, and premature publication of
  fully automated work.

## Repo-Specific Experiment Loop

1. Generate candidate research questions.
   Keep ideas scoped to inventory control: policy design, baseline calibration,
   demand/lead-time robustness, risk-sensitive objectives, training stability,
   scaling behavior, and experiment orchestration. Reject ideas that require
   changing simulator semantics unless a human explicitly opens that work.

2. Run a staged experiment tree.
   Suggested stages:
   - preliminary viability: tiny seeded rollout or short PPO smoke
   - tuning: hyperparameters, `(s, S)` parameters, reward weights, or policy knobs
   - main execution: full candidate evaluation against baselines
   - ablation: remove or vary each claimed mechanism
   - replication/aggregation: multiple seeds, mean/s.d., and held-out scenarios

3. Define node records.
   Each node should capture: hypothesis, allowed files/configs, diff, command,
   seed, scenario, hardware, metrics, plots/tables, runtime, failure mode, notes,
   and artifact paths. A node should be reproducible without relying on chat
   history.

4. Use automated review as a gate.
   Review candidates for:
   - simulator-contract compliance
   - baseline comparison quality
   - metric/KPI consistency
   - ablation coverage
   - seed robustness
   - GPU hot-path safety
   - overclaiming or unsupported conclusions

   Automated review should flag risk and prioritize human attention; it should
   not approve merges or scientific claims by itself.

5. Promote claims only after replication.
   A candidate is not a discovery because one run improved total cost. Require
   held-out seeds, scenario checks, KPI decomposition, `(s, S)` comparison, NN
   baseline comparison when relevant, and ablations that support the proposed
   mechanism.

## Practical Defaults

- Start with template-based automation: known configs, known simulator, known
  training loop, narrow mutation surface.
- Use template-free exploration only for analysis scripts or isolated heuristic
  prototypes, not for core simulator code.
- Make every generated experiment write structured metrics and plots.
- Prefer small, cheap stage-1 experiments; spend GPU budget only after viability.
- Add replication nodes before believing a result, and aggregation nodes before
  summarizing it.
- Maintain a concise research journal in artifacts or MLflow, not in chat only.
- Use `NVIDIA Nemotron 3 Super 120B-A12B BF16` as the target LLM for
  discovery-agent idea generation, critique, review assistance, and write-up
  drafting when available through the configured service profile.
- Keep final write-ups human-reviewed and clearly label AI-generated material.

## Warning Signs

- The agent creates a plausible paper narrative before the experiments support
  it.
- A single lucky seed is treated as evidence.
- Plots or tables disagree with logged metrics.
- Ablations are missing, weak, or selected after seeing the result.
- Automated review rewards presentation polish over simulator correctness.
- The search spends most nodes debugging avoidable interface errors.
- Generated claims exceed what the evaluator, scenarios, or baselines tested.
- The system modifies simulator semantics to make a research claim easier.
