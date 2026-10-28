# Why hybrid PPO training stops improving

Forensic diagnostic for subject `experiment-fc54f756-1594-4199-8ae6-f9cf5e5635f0`, diagnostic assignment `experiment-b912d7f6-2237-49f4-b873-605af2a43f76`, Arena job `subagent-run-ad2cefe0-1fa3-4a41-aeed-08e305aed7f5`. This is an investigation, not a policy competition or deployment selection. The parent training, configuration, checkpoints and final-confirmation data were left untouched. All new execution was on CPU; additional GPU consumption was **zero**.

## Finding

**There are two distinct problems. The clearest confirmed mechanism is drift in the upstream order gates, coupled with an objective/deployment mismatch.** PPO optimizes Bernoulli-gated sampled orders; validation deploys a hard threshold at probability 0.5 and conditional median quantities. For the inspected low-rate branch, sampled native cost improves while deterministic deployed cost worsens. Restoring the source gate function on the same late quantity function removes most of the deterministic deterioration. The reverse substitution reproduces it. In the higher-rate branch, both sampled and deterministic cost deteriorate, predominantly through increased holding cost; restoring source gates also removes nearly all its deterministic deterioration. Thus the failure is not simply “PPO cannot improve its sampled objective,” and mismatch alone does not explain every branch.

**The critic also has a confirmed finite-horizon value-calibration problem that corrupts the advantage signal.** It has no episode phase or remaining-horizon input, while rewards have 60 zero-reward warmup days and a hard terminal at day 425. Its nearly time-constant prediction cannot represent the changing remaining cost on otherwise similar physical states. Independent full-return checks find large phase-dependent error despite high explained variance against its own bootstrapped targets. An independently calibrated phase/SKU value offset reduces those errors and removes the dominant advantage offset. The controlled one-update test improves sampled native cost by about 50,000 against an otherwise identical update, establishing a causal effect on the sampled objective in that test. It does **not** fix deterministic deployment. A unique ultimate cause of the higher-rate sampled deterioration remains unresolved; the exact missing test is stated below.

No reward-sign, SKU-index, likelihood/Jacobian, snapshot-aliasing, GAE-mask, or basic restoration bug was found by the focused checks. This is bounded evidence, not a universal proof of correctness.

## Design and immutable evidence

The investigation executed the five stages in [the requested plan](../../plans/hybrid-ppo-learning-diagnosis.md): freeze and audit; numerical/data-flow checks; sampled versus deployed replay; independent value/advantage checks; controlled interventions. No final-confirmation file or result was read. Reads were explicitly restricted to source snapshots, training manifests/histories, named development checkpoints, and complete `validation-*` records.

The [freeze manifest](../../runs/hybrid-ppo-learning-diagnosis/frozen/manifest.json) records source paths, SHA-256 and byte counts for 601 copied artifacts. Files were read twice and rejected if changing. Checkpoint selection was diagnostic and fixed before new comparisons:

| Local name | Checkpoint | Role | Policy SHA-256 |
|---|---|---|---|
| source | single continuation, update 4 | Common actor, critic and optimizer source | `995bd9ae518ae9177927e212173e6b1f7f3f5827dc2b862ff58377201f68192a` |
| early | setting 0, seed 42, update 4 | Early local validation improvement | `e27723378341416e99a7955e1b6c45e73aece2648395d04b24013706ecefa4f8` |
| low_early | setting 2, seed 42, update 16 | Low-rate early local best; fixed-state audit | `5e941ae64d01b94f34d7b5bc6608615f3595826341a91a1b4cad557263706850` |
| low_late | setting 2, seed 42, update 112 | LR 3e-6, clip 0.1, degraded deployment | `4f010ab79c321f2dd604fd70ad1cfa8e478bb139b9dae96a71b91613c305ac90` |
| high_late | setting 1, seed 42, update 112 | LR 1e-5, clip 0.2, degraded deployment | `063de202ea7822bd516c86d97567be458993a0519637f5addca0a88794ed0329` |

The common training-state hash is `88e2974b340fb9df78d41ba39edab34b2e6d478bff2d9759ab3e769209e2e5ac`; all other matching training-state hashes are in the manifest. Five unmodified subject source files are retained alongside this report, and their hashes are recorded. These copies are forensic inputs, not a proposed second trainer implementation.

The subject's primary reporting parent remains the tuned all-node (s,S) experiment `experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52`, historical cost 16,121,494.0625. That unmatched historical figure is not a causal comparator here. The matched causal comparator is the identical common pretrained source. B1 and the parent were not retuned or reevaluated, because this investigation does not claim a candidate wins against them.

### Contracts and streams

The unchanged native `retail_10n_2000sku_v1` graph has ten nodes and 2,000 SKUs. Each SKU observation contains 24 signed-log1p dynamic features and 131 static public features, shape `[batch, SKU, 155]`. The actor has two 256-unit SiLU hidden layers and controls four supplier-to-DC routes per SKU; frozen retailer rules control their own requests. The native simulator owns accepted shipments, costs and transitions. The critic is a separate MLP. Actions are nonnegative physical-unit requests, with Bernoulli gates and bounded LogNormal spread. Alternative-route medians use the frozen reference and demand prior; primary medians are unbounded. All portable actor/reference/projection tensors were reloaded and checked.

New evaluations use **425 simulation days = 60 warmup + 365 measured**, ordered two-environment groups, native demand and lead-time generators, and independent action RNGs. CPU streams are not claimed identical to CUDA streams. Within every comparison, demand and lead-time byte hashes must match exactly. Cost is taken from native KPI counters and independently reconciled to the sum of detailed all-node SKU rewards; tolerance is the existing float32 accounting tolerance, not loosened to obtain results.

Diagnostic episode labels are 946000000–946000007. Sampled action repeats use 946100001, 946100002 and 946100003. Action RNGs are separate from both exogenous generators; repeats are independent within each exogenous group and are paired between policies. Each repeat seed is reused across groups, so reported bootstrap intervals are conditional on those action draws. Late-policy comparisons use four exogenous groups (eight episodes) and three sampled action repeats; early-policy, gate substitutions and update interventions use two groups (four episodes). These small diagnostic intervals are not final policy confirmation.

Independent intervention training uses labels 946200010–946200011 with action seed 946210001; independent calibration uses 946200012–946200013 with seed 946210003. Neither uses the diagnostic evaluation trajectories. Additional numerical and restoration namespaces are recorded in [execution.json](../../runs/hybrid-ppo-learning-diagnosis/execution.json).

## Earliest divergence and the gate mechanism

Frozen development results already show the low-rate branch improving from source cost 15,688,745.48 to 15,687,823.80 at update 16, then worsening to 15,691,476.29 at update 32 and 15,747,284.28 at update 112. The higher-rate branch is worse at its first saved validation, update 4 (15,690,783.35), and reaches 16,389,714.52 at update 112. These are complete 128-episode development validations, not new confirmation results. Checkpoints before update 4 are not available, so the first exact cost-diverging optimizer minibatch cannot be reconstructed.

The precursor exists at the common source, before the first new actor update: large phase-dependent value error. Historical actor/critic fitting does not eliminate it. Across the frozen low-rate history's 128 updates there were **zero KL stops**. Nonterminal rollouts had mean explained variance 0.99872 and value MSE 2.09 against frozen bootstrapped targets; terminal-crossing rollouts had explained variance 0.85560 and MSE 462.29. Mean surrogate loss changed from +0.7227 to −0.2775 across those two rollout classes. The higher-rate history shows the same phase pattern. This is evidence to investigate targets, not proof by “large loss.”

On identical source-visited observations sampled every eighth day, late low-rate primary gates switch from off to on in 16.09% and 11.35% of rows for the two DCs. Neither alternative gate crosses 0.5 on that sample. Early checkpoint primary flip rates are already 0.327% and 0.796%; thus the drift is visible before the large late cost increase. The high-rate late primary off-to-on rates reach 85.36% and 48.02% on the same source observations. These are fixed-state comparisons, not frequencies on each policy's own state distribution.

Cumulative joint KL from the common source on these observations is 0.3468 mean / 1.9877 p99 / 4.3449 maximum for low_late, and 3.5179 / 9.2094 / 13.2354 for high_late. Small rollout-to-rollout KL does not constrain cumulative drift from the common source. The source-to-early KL mean is 0.00569. The optimized sampling rule is in [policy.py](policy.py):334–354; the hard deployed rule is at lines 356–364; the clipped sampled likelihood objective is in [continuation.py](continuation.py):166–190. Detailed gate, median, spread and optimizer evidence is in [states.json](../../runs/hybrid-ppo-learning-diagnosis/states.json) and each [paired record](../../runs/hybrid-ppo-learning-diagnosis/paired).

For a route with probability p, normalized log median μ, scale s and spread σ, the sampled expected request is `p*s*exp(μ+σ²/2)`. Deployment instead uses `1[p>=0.5]*s*exp(μ)`. Reducing already-subthreshold alternative gate probabilities can save sampled fixed ordering and shipping costs while changing no alternative deterministic action. Meanwhile, primary gate movement crosses the deterministic threshold, changes replenishment timing, and raises inventory. State feedback then changes later observations; this is why the substitutions were tested through full native trajectories, not merely by counting threshold crossings.

New paired native cost differences are shown below. Positive means worse than the common source. Intervals resample whole exogenous groups 20,000 times after averaging action repeats; they are small-sample, conditional diagnostic intervals.

| Policy | Deterministic cost delta [95% interval] | Sampled cost delta [95% interval] | Exogenous groups |
|---|---:|---:|---:|
| early | +439 [-450, +1,328] | +8,722 [+8,015, +9,430] | 2 |
| low_late | +56,066 [+44,952, +63,428] | -54,719 [-59,258, -50,180] | 4 |
| high_late | +695,636 [+678,854, +706,489] | +866,948 [+856,453, +877,444] | 4 |
| untouched | -1,452 [-4,675, +1,770] | +2,967 [+2,611, +3,324] | 2 |
| phase_corrected | +3,243 [-2,175, +8,660] | -47,070 [-47,910, -46,230] | 2 |

The three independent sampled-repeat mean differences are:

- low_late: -53,870, -51,102, -59,184.
- high_late: +867,252, +868,467, +865,126.

On the first two exogenous groups, the unmodified low_late and high_late deterministic deltas are +62,057.5 and +703,492.0. Use those matched controls for the substitutions:

| Gate function | Quantity function | Deterministic delta versus source [95% interval] |
|---|---|---:|
| source | low_late | +6,711 [+5,334, +8,088] |
| low_late | source | +63,682 [+63,146, +64,218] |
| source | high_late | +9,103 [+8,945, +9,262] |
| high_late | source | +780,570 [+777,006, +784,134] |

Restoring source gates removes **89.2%** of the low-rate and **98.7%** of the high-rate deterministic deterioration on these matched groups. Keeping late gates with source quantities reproduces or exceeds it.

| Late policy / mode | Holding | Lost-sales penalty | Fixed ordering | Shipping |
|---|---:|---:|---:|---:|
| low_late / deterministic | +125,800 | -108,728 | +31,000 | +7,992 |
| low_late / sampled | +131,144 | -77,567 | -82,362 | -25,935 |
| high_late / deterministic | +749,088 | -169,530 | +104,859 | +11,218 |
| high_late / sampled | +995,431 | -125,883 | +12,684 | -15,285 |

Variable-ordering deltas are zero. Rounded component sums can differ slightly from total-cost deltas because native counters accumulate float32 values.

**Matched phase-correction intervention:** relative to the unchanged one-update control, sampled cost improves by **50,037**, with a conditional interval [−51,233, −48,841]. Deterministic cost instead worsens by **4,695**, interval [+2,500, +6,891]. Thus correcting the advantage signal improves the objective actually sampled by PPO in this controlled test, but does not fix its deterministic deployment objective. This is one update, not evidence of a long-run cure.

The deterministic gate substitutions are surgical behavioral interventions. `low_late_gates_source` computes source logits and late medians on the same current state; `source_gates_low_late` computes late logits and source medians. Both preserve retailer rules, native dynamics, horizon, exogenous streams and all other distribution tensors. The equivalent high-rate substitutions give the same qualitative result. They are diagnostic functions, not exported or selected deployment policies. Gate-versus-quantity effects can interact, so their cost differences are not an additive decomposition.

## Critic and advantage diagnosis

The critic consumes the same clock-free features as the actor: [policy.py](policy.py), lines 191–230 and 367–383. Collection evaluates that critic before and after the native transition ([training.py](training.py), lines 196–212). GAE uses gamma 1 and lambda 0.95, with a terminal mask ([training.py](training.py), lines 16–29), then only divides by pooled RMS (lines 257–260). Optimizing 4,000 critic minibatches fits those frozen, critic-dependent targets; it does not make them unbiased estimates of remaining finite-episode cost.

On a fresh sampled source trajectory, mean predicted value is approximately −10.69 throughout measurement. Independent remaining Monte Carlo returns average −73.18 on days 60–127, −51.58 on days 128–255, −23.33 on days 256–383, and −4.66 on days 384–424. Units are native SKU cost divided by 100. Late critics drift to approximately −73 to −75 across the episode rather than acquiring the required remaining-time slope. The early measurement value can therefore look more plausible while the late-episode value becomes much worse.

For roughly stationary observations and a negative mean daily reward r, the clock-free prediction supplies little expected `V(next)-V(now)` cancellation. Interior GAE then contains a component approximately `r/(1−0.95) = 20*r`, even when that component is largely unrelated to the action just taken. Near the finite terminal, masking a large negative V produces the opposite, positive pulse. Synchronized 128-day rollouts make this phase alternation visible across all 32 environments at once. This explains why more critic fitting and smaller actor steps leave the systematic problem intact. It does **not** imply that an action-independent baseline offset changes the exact population policy gradient; finite sampled gradients, lambda bootstrapping, normalization and clipped reuse must be distinguished from that ideal identity.

The independent calibration test estimates only `b(day,SKU)=mean_calibration[full_return−V]`, then adds b to V and the correctly shifted b to successor V. It uses another complete native trajectory with independent exogenous **and** action randomness. It does not center a minibatch or fit the evaluation data. On the separate training trajectory:

| Decision-day interval | Original V versus full-return RMSE | Phase-corrected RMSE |
|---|---:|---:|
| 0–59 | 91.49 | 2.19 |
| 60–127 | 81.96 | 2.07 |
| 128–255 | 54.48 | 1.70 |
| 256–383 | 19.61 | 1.12 |
| 384–424 | 8.63 | 0.51 |

The first 128 days' unnormalized GAE has mean −2.3278, RMS 3.5901 and **99.10% negative** entries. Phase correction gives mean −0.00587, RMS 0.33057 and 50.19% negative entries. Pooled RMS otherwise scales the much smaller action-dependent residual by the large phase/cost component. All SKU cost quintiles exhibit value-error reduction; per-quintile SKU identities and errors are in [advantages.json](../../runs/hybrid-ppo-learning-diagnosis/advantages.json).

The fixed-data, pre-update actor gradient has norm 1.2203 with original GAE and 0.1001 with corrected GAE. Its cosine with an independently baseline-corrected, full-return score-function estimate rises from 0.0493 to 0.5781. That Monte Carlo estimate is itself noisy and shares this training trajectory, so these cosines are a diagnostic of signal contamination, not proof of the true expected gradient. Route-head gradients are retained in the same artifact. [value-residuals.json](../../runs/hybrid-ppo-learning-diagnosis/value-residuals.json) additionally records every SKU and all four routes conditioned on sampled gate on/off; these are association checks, not counterfactual route values. Reproduce it with `summarize_value_residuals.py --training TRAINING_TRAJECTORY --calibration CALIBRATION_TRAJECTORY --output OUTPUT.json` through `uv run --frozen python`, using the same independent inputs as the advantage check.

### Matched one-update intervention

Both arms reload the exact source actor, critic and inherited Adam moments, use the same 128 days × two environments × 2,000 SKUs, the same shuffles, LR 1e-5, spread LR 1e-6, clip 0.2, entropy coefficient 0.001, gradient bound 0.5 and four epochs. Each executes 252 actor and 252 critic minibatches. Only actor advantages differ. Both critics fit the **same original frozen targets**, and critic fitting occurs after the actor loop, so critic updates cannot confound this actor comparison. The independently calibrated offset is the single intervention; actor inputs remain unchanged.

This is a bounded CPU diagnostic with 512,000 SKU transitions, not the production batch of 8,192,000 or a completed retraining. The exported diagnostic bundles reload with exact deterministic actions. [intervention-independent/results.json](../../runs/hybrid-ppo-learning-diagnosis/intervention-independent/results.json) records before-state identity, steps and advantage statistics. The paired native evaluation above determines the cost conclusion. An improvement in value RMSE must not be relabeled as policy improvement.

## Data-flow and numerical audit

| Item | Evidence and outcome |
|---|---|
| Cost sign, scale, attribution | [simulation.py](simulation.py):123–135 sums native detailed costs over nodes/components, reconciles native scalar reward/components, then returns negative SKU cost /100 after day 60. Every diagnostic full episode also reconciles native KPI total cost with independently accumulated SKU returns. No sign or unit reversal found. |
| Warmup, temporal alignment, reset/bootstrap | Pre-action state/action and post-transition reward/successor are aligned at [training.py](training.py):196–225. Warmup retains physical evolution but has zero immediate reward. Terminal day 425 zeroes bootstrap and recursion; ordinary rollout boundaries use the actual successor. A hand-computed four-step example includes both terminal and nonterminal boundaries and passes. |
| State aliasing | Dynamic features are newly concatenated/transformed tensors, not views into mutable native state. A native step leaves saved dynamics bit-exact. Collection runs under `no_grad`, then stacks before optimization. |
| Flattened SKU indices | `[time,batch,SKU]` flattening makes `idx % num_skus` correct. Independent sampled-row comparison reproduces full-batch static features exactly. |
| Likelihood and physical Jacobian | [policy.py](policy.py):313–354 includes Bernoulli mass and only active LogNormal density, with `−u−log(scale)`. Independent `torch.distributions.LogNormal(mu+log(scale),sd)` density differs by only 3.35e-8. The four-route product excludes retailer actions. |
| Analytic KL and effective quantities | Independent 200,000-draw KL check gives 0.047468 versus analytic 0.047414. Same effective reference-bounded μ is used for sampling, likelihood and decoding; scale/Jacobian cancels in ratios and KL. Tail KL and cumulative source KL are recorded separately from mean stopping checks. |
| Frozen targets and old/current separation | Rollout outputs and GAE are detached/frozen before actor changes. Neither actor nor critic loop rewrites the batch targets. Shared reference networks have no gradients and are excluded from optimizers. Separate actor/critic parameter ownership is checked in [continuation.py](continuation.py):56–64. |
| Optimizer moments and initialization | All five inspected actor bundles match their exact sibling training-state tensors; references, prior and scales match source. Source Adam counters are actor 8,000 and critic 16,000. The existing 16-branch initialization audit confirms equal source weights/moments and distinct action/shuffle/exogenous streams. Branching deliberately resets collectors and RNGs, rather than claiming exact continuation of the source trajectory. |
| Save/restore | [continuation.py](continuation.py):315 onward restores tensors, replays only exogenous bytes for stream hashes, verifies RNG states and reconstructs native policy inputs. A new CPU save/fresh-reconstruction test reproduces all 14 next-batch tensor fields and stream hashes exactly. This does not claim CPU/CUDA RNG equivalence. |
| SKU independence and weighting | Public graph and subject perturbation evidence support per-SKU factorization for this scenario. Uniform flattened sampling weights each SKU transition equally. Averaging rather than summing is a global scale, not an indexing bug. Shared representation and pooled RMS nevertheless mix very different cost scales; independent quintile checks quantify the resulting error. No new claim for capacity-coupled networks. |
| Hidden phase and pipeline age | Phase exclusion is confirmed by source and identical features assigned different collector phases. Total inbound stock aggregates arrival buckets; pipeline-age partial observability remains a possible additional critic limitation, not isolated here. |
| Terminal stock and long credit assignment | Native terminal zero bootstrap is intentional and correctly implemented; no invented salvage or liquidation reward was introduced. Lambda 0.95 attenuates a signal 100 days away by about 0.0059. The full-return checks expose the missing time slope; they do not identify a separate physical liquidation bug. |

Focused evidence is [math.json](../../runs/hybrid-ppo-learning-diagnosis/math.json), [restore/result.json](../../runs/hybrid-ppo-learning-diagnosis/restore/result.json), [states.json](../../runs/hybrid-ppo-learning-diagnosis/states.json), and the frozen existing audits. The restored batch hash is `17e242f2eaa46c83decab20f17958b940c6f6a8c358666d217987e6ab1619925`.

## What is confirmed, and what remains unresolved

1. **Confirmed causal behavioral mechanism:** changed primary gate functions cause nearly all inspected late deterministic deterioration, through changed replenishment timing and inventory/holding cost. Reciprocal gate/quantity substitutions reproduce and remove the effect on matched native streams.
2. **Confirmed objective mismatch:** the inspected low-rate branch improves sampled expected cost over the repeated diagnostic draws but worsens deterministic cost. A deployment-only gate-threshold result cannot be read as the sign of the sampled PPO objective.
3. **Confirmed value/advantage defect:** hidden finite-horizon phase and incorrect phase calibration dominate current value errors and the first-rollout advantage offset. Independent calibration removes most value error and substantially changes the actor-gradient direction, and the matched correction improves sampled cost. High explained variance against old bootstrapped targets was not evidence of accurate remaining returns.
4. **Not established:** that a clock-aware critic alone prevents long-run gate drift or fixes the higher-rate sampled regression. The limited update intervention is reported including negative deployment results. A causal explanation of why every late gate update was chosen cannot be reconstructed from checkpoints and aggregate histories alone.
5. **Lower-ranked hypotheses:** missing pipeline-age information, inherited Adam momentum, entropy-driven gate drift, and finite-sample clipped-surrogate bias may interact. Correctly inherited moments are verified; superiority of resetting them is not tested or asserted. The evidence does not justify a generic learning-rate/clip sweep.

The **smallest directly evidenced behavioral correction** is to retain the source gate function while changing quantities; it removes most measured deterministic regression in the disposable ablation. This is a diagnostic recommendation for a controlled follow-up, not authorization to replace the live parent or a claim of a trained winner. The smallest evidenced training correction is phase-correct advantage construction: it improves sampled cost in the matched update. A practical follow-up is to provide remaining-horizon/measurement-phase information to the critic and verify its full-return calibration. This must be paired with an agreed optimization/deployment action rule; otherwise the measured deterministic ranking reversal remains. Evaluate both sampled and deployed return while that contract is resolved. Do not change the actor's observation contract or switch live deployment to stochastic actions on the strength of this report.

The exact missing discriminating test for the remaining learning-cause question is a production-shape, multi-rollout paired continuation from one immutable source, original critic versus a phase-aware critic validated against independent full returns, with actor/action contract fixed, matched exogenous/action streams and identical optimizer state; include terminal-crossing rollouts and evaluate both sampled and deterministic cost. Record per-rollout phase residuals and gate movement. This would test whether corrected advantages prevent the later gate drift, rather than merely changing a first update. Pipeline-age and optimizer-reset ablations should follow only if this test fails. The present evidence does not warrant claiming that test passed.

The conclusion would be weakened by failure of the gate substitution effect on additional fresh groups, or by disappearance of the sampled/deployed sign reversal under enough independent repeats. A value correction that removes phase error yet leaves long-run gate drift unchanged would falsify the claim that phase bias is its principal learning cause. That last claim remains a hypothesis here.

## Reproduction, validation and limits

Use the existing locked environment. Source and generated evidence remain under this diagnostic's directories. Paths below are repository-relative; site-specific input locations are recorded only in the artifact manifest and obtained through the cluster connection skill.

```bash
# Optional reconstruction of the exact allowlisted evidence set; use a fresh destination.
uv run --frozen python src/hybrid-ppo-learning-diagnosis/freeze.py --subject "$SUBJECT_ROOT" --output runs/hybrid-ppo-learning-diagnosis/frozen

uv run --frozen python src/hybrid-ppo-learning-diagnosis/check_math.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --output runs/hybrid-ppo-learning-diagnosis/math.json
uv run --frozen python src/hybrid-ppo-learning-diagnosis/check_restore.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --output runs/hybrid-ppo-learning-diagnosis/restore

uv run --frozen python src/hybrid-ppo-learning-diagnosis/probe.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --output runs/hybrid-ppo-learning-diagnosis/paired --policies source low_late high_late --groups 4 --repeats 3
uv run --frozen python src/hybrid-ppo-learning-diagnosis/probe.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --output runs/hybrid-ppo-learning-diagnosis/paired --policies early --groups 2 --repeats 3
# Gate substitutions use --deterministic-only --gate-policy source with late policies;
# reciprocal substitutions use --policies source --gate-policy low_late (or high_late).

uv run --frozen python src/hybrid-ppo-learning-diagnosis/probe.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --output runs/hybrid-ppo-learning-diagnosis/training-independent --policies source --groups 1 --repeats 1 --capture --sampled-only --label-start 946200010 --action-seed-start 946210001
uv run --frozen python src/hybrid-ppo-learning-diagnosis/probe.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --output runs/hybrid-ppo-learning-diagnosis/calibration-independent --policies source --groups 1 --repeats 1 --capture --sampled-only --label-start 946200012 --action-seed-start 946210003
uv run --frozen python src/hybrid-ppo-learning-diagnosis/intervene.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --training runs/hybrid-ppo-learning-diagnosis/training-independent/source-full-trajectory.pt --calibration runs/hybrid-ppo-learning-diagnosis/calibration-independent/source-full-trajectory.pt --output runs/hybrid-ppo-learning-diagnosis/intervention-independent
uv run --frozen python src/hybrid-ppo-learning-diagnosis/probe.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --bundle-root runs/hybrid-ppo-learning-diagnosis/intervention-independent --output runs/hybrid-ppo-learning-diagnosis/paired --policies untouched phase_corrected --groups 2 --repeats 3
uv run --frozen python src/hybrid-ppo-learning-diagnosis/check_advantages.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --training runs/hybrid-ppo-learning-diagnosis/training-independent/source-full-trajectory.pt --calibration runs/hybrid-ppo-learning-diagnosis/calibration-independent/source-full-trajectory.pt --output runs/hybrid-ppo-learning-diagnosis/advantages.json
uv run --frozen python src/hybrid-ppo-learning-diagnosis/check_states.py --frozen runs/hybrid-ppo-learning-diagnosis/frozen --trajectory runs/hybrid-ppo-learning-diagnosis/paired/source-full-trajectory.pt --output runs/hybrid-ppo-learning-diagnosis/states.json
uv run --frozen python src/hybrid-ppo-learning-diagnosis/analyze.py --root runs/hybrid-ppo-learning-diagnosis
uv run --frozen ruff check src/hybrid-ppo-learning-diagnosis
uv run --frozen ruff format --check src/hybrid-ppo-learning-diagnosis
```

The initial source probe additionally used `--capture` to retain the source-visited state sample used by `check_states.py`. Existing completed JSON records are skipped by `probe.py`; use a fresh output directory to rerun simulation. Bundle export refuses to overwrite an existing directory. The manifest identifies the exact frozen input set rather than suggesting that a later live freeze would recover the same histories.

All new numerical checks, native episodes, one-update interventions and reloads ran on CPU with one Torch thread per process, Python 3.13.16, Torch 2.14.1+cu130 and Inventory Lab 0.2.0. Scheduler inspection initially found all 16 GPUs occupied by the subject. CPU work was sufficient, so no GPU job was queued, no subject job was preempted, no GPU-hour budget was added, and the final reserve was preserved. This report is not a GPU training proof of life or a production-scale intervention validation.

Preserved diagnostic failures: the first standalone KL Monte Carlo oracle omitted a required batch expansion for BCE logits and failed before simulation; the corrected independent check passes. A fixed-state `torch.distributions` Bernoulli KL oracle produced infinity from saturated float probabilities; it was replaced by stable log-probability differences with float64 evaluation, not by clipping or substituting nonfinite policy outputs. A pilot phase-offset comparison reused action noise between training and calibration; its artifacts remain under `intervention/`, but its cost conclusions were excluded and the independent replacement was used. The frozen subject code emits a scalar-conversion warning while recording KL; no training failure is inferred from that warning.

Completion checks verified all **601 frozen artifacts**, **80 complete paired group records / 160 full evaluation episodes**, and exact exogenous stream equality across every policy and action repeat. Focused checks, scoped Ruff lint/format and compilation passed; invalid group-count configuration was rejected before simulation as expected. See [completion.json](../../runs/hybrid-ppo-learning-diagnosis/completion.json) and [artifact-hashes.json](../../runs/hybrid-ppo-learning-diagnosis/artifact-hashes.json).

No five-metric Arena ranking record was manufactured. The diagnostic bundles, costs and conclusions belong to this investigation only. The exact remaining uncertainty is causal attribution of long-run learning drift, not whether the inspected gate drift, deployment mismatch or value-calibration errors exist.
