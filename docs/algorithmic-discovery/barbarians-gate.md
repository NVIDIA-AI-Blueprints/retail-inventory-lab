# Barbarians At The Gate Distillation

Source: "Barbarians at the Gate: How AI is Upending Systems Research"
(arXiv:2510.06189v3).

## Core Takeaway

The paper argues that systems research is unusually well suited to AI-driven
algorithm discovery because good systems problems have reliable verifiers:
candidate algorithms can be implemented in a simulator or system, run on
representative workloads, and compared against baselines.

For `inventory-lab`, this reinforces a simple operating model: humans define the
inventory-control problem, simulator contract, workloads, metrics, constraints,
and allowed mutation scope; agents search over policies, heuristics, configs, and
training recipes; the GPU simulator and validation stack decide what survives.

## Findings To Reuse

- ADRS means `prompt -> candidate -> evaluator -> storage -> selector -> prompt`.
  It automates solution design and evaluation, not problem formulation or final
  judgment.
- Simulator-backed verification is the main advantage. A fast, faithful simulator
  makes hundreds of candidate evaluations practical before expensive real or
  large-scale runs.
- Localized mutation works best. Current agents are strongest when changing small
  algorithmic surfaces such as schedulers, allocators, load balancers, cache
  policies, and placement heuristics.
- Clean starting programs matter. Weak or buggy baselines waste iterations on
  repairs; overly strong or overly abstract baselines can trap search in shallow
  tweaks. Prefer simple, correct, readable baselines.
- Prompt hints are a control knob. Too few hints can loop; too many can cause
  premature convergence. Add human hints when search stalls or repeats failures.
- Model ensembles help exploration and refinement. Reasoning models can supply
  larger jumps; cheaper/faster models can refine and sample more candidates.
- Evaluators must prevent overfitting and reward hacking. Use diverse traces,
  held-out workloads, hard constraints, adversarial cases, and semantic checks.
- Candidate retention shapes outcomes. Greedy selection converges too early;
  random selection wastes budget. Diversity-preserving selectors are preferred.

## Repo-Specific Discovery Loop

1. Frame a systems-style discovery task.
   Good targets: inventory policy rules, replenishment heuristics, safety-stock
   calibration, PPO hyperparameters, policy architecture knobs, sweep spaces,
   scenario-specific baselines, and evaluation/reporting heuristics.
   Poor targets without explicit approval: transition order, action semantics,
   cost definitions, graph schema, allocation invariants, or GPU hot-path rules.

2. Define the allowed mutation scope.
   Restrict candidates to specific files, config keys, or plugin functions. Make
   simulator semantics read-only by default. If the goal is algorithmic insight,
   avoid letting candidates win by calling a high-level solver or bypassing the
   intended control problem.

3. Build a reliable evaluator.
   Required signals should include:
   - config/schema validity
   - invariant and smoke-test pass/fail
   - cost decomposition and total cost
   - fill rate, lost sales, stockouts, service level
   - VaR/CVaR or tail-risk metrics when relevant
   - rollout/training throughput
   - comparison to `(s, S)` and current NN baselines

   Treat semantic failures as disqualifying, not as soft penalties.

4. Separate training, validation, and final evaluation workloads.
   Use small sampled traces/scenarios during search, broader held-out seeds and
   scenarios for validation, and full-scale or multi-GPU runs only for finalists.
   Track when a candidate overfits one topology, seed, SKU mix, or demand pattern.

5. Store the search trajectory.
   Persist candidate diff, prompt summary, metrics, seed set, scenario, hardware,
   runtime, failure category, and artifacts. Review not only the winner, but the
   trajectory: repeated failures often reveal missing constraints or better prompt
   hints.

6. Promote only robust, understandable results.
   Before merging, require fixed-seed reruns, held-out scenario checks, KPI
   decomposition review, baseline comparison, GPU hot-path review, and a short
   explanation of the algorithmic idea.

## Failure Modes To Guard Against

- Syntax/interface failures: candidate does not fit the expected policy/config
  API.
- Budget exhaustion: candidate times out, allocates too much GPU memory, or makes
  evaluation too slow for the search loop.
- Premature convergence: search keeps polishing one local optimum.
- Stuck loops: candidates rename, reformat, or make near-duplicate edits without
  changing behavior.
- Mutation drift: edits contradict earlier working ideas or modify unrelated
  code.
- Misaligned objectives: total cost improves while service or tail risk gets
  worse.
- Shallow optimization: gains come from bypassing the intended algorithmic task.
- Overfitting: candidate wins on sampled seeds/traces but fails held-out
  workloads.
- Reward hacking: candidate exploits evaluator loopholes or changes accounting.

## Practical Defaults

- Start with a narrow, correct baseline and a small mutation surface.
- Use a cascaded evaluator: static checks, tiny rollout, batched smoke, scaled
  smoke, then full training/evaluation.
- Keep a held-out scenario/seed set invisible to the search prompt.
- Prefer diversity-preserving selection over only keeping the current best score.
- Use the routed large, small, coding, and code-review model profiles in
  `docs/agent_roles_and_routing.md` for LLM-backed proposal, mutation, critique, or promotion
  drafting.
- Add hints only after observing repeated failure patterns.
- Penalize complexity unless it produces clear, reproducible KPI gains.
- Treat ADRS as a research assistant: useful for generating candidates and
  exposing ideas, not for redefining the inventory MDP.
