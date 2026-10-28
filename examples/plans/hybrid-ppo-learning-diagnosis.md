# Root-cause investigation: hybrid PPO learning deterioration

Diagnostic experiment: experiment-b912d7f6-2237-49f4-b873-605af2a43f76.
Subject/parent: experiment-fc54f756-1594-4199-8ae6-f9cf5e5635f0.
User explicitly requested identifying why training is not improving. Execute this
investigation now; this is not a new policy candidate or a hyperparameter sweep.
Report: src/hybrid-ppo-learning-diagnosis/README.md.
Evidence: runs/hybrid-ppo-learning-diagnosis/.

## Scope and ownership

Use the Arena developer for implementation, debugging and diagnostic execution.
Work in the diagnostic source/run directories and immutable copies of relevant
parent checkpoints/code. The main experiment is actively running in a separate
developer thread: do not pause/cancel it, edit its code/configuration, overwrite
its evidence, modify installed Inventory Lab, or change its deployment selection.
Read parent reports and plans, source snapshots, histories and validation outputs.
Use stable complete files, recording hashes; live JSON may be mid-write.

The subject's parent/reporting baseline is the tuned all-node (s,S) experiment
experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52, recorded cost16,121,494.0625.
B1 (fixed newly tuned retailers/native upstream) is secondary. Neither a comparison
to a historical cost nor a tiny best-checkpoint gain proves the cause of learning
regression. Keep the subject's final confirmation episodes untouched; use newly
reserved disjoint diagnostic streams for new simulations and label them diagnostic.

## Established observations and falsifiable question

The earlier NaN failures were addressed with observation compression, calibrated
alternative medians and checks. Parallel continuation now has separate critic
updates, lower actor LR and matching reference state. Sixteen branches share one
pretrained actor/critic/optimizer source; this is conditional branching, not sixteen
independent end-to-end retrainings. Recent branches execute4,000 critic minibatches
per rollout; many have no actor KL stops. Nonetheless later deterministic validation
costs worsen, and the best recorded continuation gain is only about0.024% over the
common source. This rules out neither critic quality nor objective/implementation
problems; finite arithmetic and high optimizer counts do not establish correctness.

Question: Which reproducible mechanism causes later policy updates to worsen
native total cost, and does a narrowly controlled intervention eliminate or reduce
that deterioration under matched fresh diagnostic conditions?

## Investigation sequence

1. Freeze a small representative evidence set: common source, an early best
   checkpoint and later degraded checkpoints from lower-LR/clip0.1 and
   higher-LR/clip0.2 branches. Audit manifests, actor/critic/optimizer/RNG identities,
   reload behavior, validation episode completion and exogenous streams. Summarize
   actual sampled-training objective, deterministic validation costs, component
   costs, route behavior, critic errors/explained variance, advantage statistics,
   gate entropy/probabilities, spreads, mean AND tail KL over time. Look for the
   earliest divergence rather than explaining only the latest failed behavior.

2. Audit actual policy-gradient data flow and update mathematics, not just config:
   negative all-node native cost sign/units; zero warmup rewards; per-SKU reward
   attribution and factorization; temporal observation/reward alignment; terminal,
   reset and rollout bootstrap masks; state snapshots/aliasing; flattened minibatch
   SKU indices; fixed rollout targets/advantages and normalization; shared critic
   targets and actor gradient isolation; actor/critic optimizer moments and counts;
   effective quantity distributions, reference residual and gate likelihood; joint
   physical-unit log probability/Jacobian; analytic KL and tail behavior; old/current
   policy separation; restored collector/RNG state and inherited optimizer behavior.
   Use independent numerical/hand-computed checks where appropriate. A passing
   self-consistency test that mirrors the same implementation is insufficient.

3. Test training-versus-deployment mismatch. On matched fresh exogenous scenarios,
   compare source/early/late policies under deterministic gate/median deployment
   and the stochastic distribution actually optimized by PPO. Use independent
   action RNG repeats, report uncertainty and do not confuse action noise with
   exogenous changes. Check whether gate probabilities crossing0.5 or order-tail
   changes explain a discontinuous deployed cost increase. Establish whether the
   expected sampled objective improves, worsens, or is not measured reliably.

4. Test critic/advantage bias if implicated. Gamma1 finite425-day objectives have
   time-dependent values, while current critic excludes remaining horizon and
   warmup/measurement phase and sees aggregated pipeline state. Diagnose value
   errors by day, phase, SKU, route and cost scale; compare GAE/bootstrapped targets
   with independent longer-return/Monte Carlo diagnostic estimates. Audit pooled
   RMS and minibatch weighting without assuming centering is automatically a fix.
   Investigate terminal inventory liquidation, long credit assignment and critic
   underfit versus drift. USER CONSTRAINT: do not add time, remaining horizon or
   warmup/measurement phase as features to either actor or critic. Phase-stratified
   analysis may diagnose boundary bias, but is not permission to add those inputs
   or use a phase-dependent correction as a production remedy. Retain any earlier
   diagnostic intervention honestly; recommend corrections respecting this limit.

5. Run the smallest causal intervention supported by steps1–4 from an identical
   checkpoint and controlled RNG/rollout data. Examples, conditional on evidence:
   correcting a proven target/indexing/likelihood bug; isolating optimizer-state
   reset versus inherited moments; corrected value targets/critic observations;
   deployment-aligned evaluation versus genuine deterioration of sampled return.
   Keep all other settings fixed, retain native simulator semantics, and compare
   the untouched implementation to the intervention on matched diagnostic data.
   No broad parameter sweep. If multiple interacting causes exist, separate their
   evidence; do not force a unique cause or call correlation proof.

## Resources and evidence requirements

Begin with existing evidence, source review and lightweight CPU checks while the
main matrix uses16GPUs. Coordinate resource usage through scheduler inspection:
never exceed16 simultaneous GPUs across subject plus diagnostic work, never
preempt subject jobs, and request at most one idle GPU for diagnostics. If all
slots are occupied, continue useful CPU/evidence work and queue bounded GPU work
until a slot frees. Use the project cluster skills; no local ad hoc GPU processes.
Predeclare at most4 additional diagnosticGPUhours and account them against the
subject's cumulative160totalGPUh envelope without consuming its final-evaluation
reserve. Avoid huge trajectory exports; retain compact failure/reproduction inputs.

Produce a standalone report with exact code references and immutable artifact
hashes, ranked hypotheses, tests and outcomes, confirmed mechanism(s), ruled-out
explanations, limitations, and smallest recommended correction. State what evidence
would falsify the conclusion. Include reproduction commands and paired uncertainty
where performance is measured. If the cause remains unresolved, say so explicitly
and identify the missing discriminating evidence rather than inventing a diagnosis.
Do not label this diagnostic report a winning deployable policy or manufacture the
five performance metrics to satisfy experiment ranking. Parent training remains
unchanged. Complete the diagnostic assignment and return the report/evidence paths.
