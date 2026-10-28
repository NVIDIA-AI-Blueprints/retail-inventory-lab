# Single GNN-PPO policy: distillation and refinement

This is the authorized execution of `experiment-7393a6e3-4a6c-4229-8f95-f073bd577258`, under [the approved plan](../../plans/gnn-ppo-challenger.md). The completed PPO reproduction and historical GNN experiments are preserved. Arena lifecycle state is manager-owned and has not been changed.

**Completed; the frozen iteration-356 GNN-PPO passed all preregistered final gates.** On 1,024 fresh native episodes, its mean cost was **15,505,661.001**, 2.337% below the uploaded PPO teacher and 3.305% below the reproduced incumbent, with improved fill/service. This is conditional evidence for one fitted seed on this scenario. All allocations used one node with eight H100s and consumed **19.07556 GPU-hours** of the 128-hour ceiling.

The [portable policy archive](../../runs/gnn-ppo-challenger/20261021-preflight/selected-policy.tar.gz), [machine-readable handoff](../../runs/gnn-ppo-challenger/20261021-preflight/README.md), and [complete evidence directory](../../runs/gnn-ppo-challenger/20261021-preflight/) accompany this report. Historical, development, selection, and final values remain separately labelled.

## Hypothesis and fixed design

A seed-42, two-layer width-64 directed residual GNN can preserve the uploaded PPO teacher's information and effective action distribution, then improve native inventory cost through a bounded PPO refinement. This tests one trained lineage on one scenario; it cannot establish training-seed reliability, architectural superiority, or equal-compute advantage.

The actor maps every original 635-feature column to canonical node or route features. It retains twelve on-hand/total-inbound columns, absolute and relative demand scales, complete lead PMFs/support, costs, bounds, finite indicators, roles, eligibility, capacities, and canonical connectivity/rank. Each independently shuffled SKU example is a separate graph, including repeated SKU identities in a minibatch. No SKU-ID embedding, clock, future randomness, pipeline age, or other-SKU dynamic state enters the actor.

Two directed residual layers have separate upstream/downstream projections. A trainable semantic route gate influences messages and begins with the repaired priority-strength-eight prior. Gate and quantity heads are shared across routes. Continuous normalization uses one fixed training-only calibration sample, pooling positions within semantic fields; constant-field scales are one. Masks, roles, ranks, connectivity, PMFs and support retain their original values.

The original Bernoulli/physical-unit LogNormal distribution, learned canonical spreads, alternate-route floor/prior/reference residual, joint per-SKU likelihood, analytical KL, and deterministic conditional-median decoder are retained. The original imitation-reference weights and transforms remain embedded immutable inference dependencies. A separate width-256 critic retains the original PPO normalization. Inventory Lab owns all simulation, feasibility, stochastic processes, costs, rewards, and KPI arithmetic.

## Frozen inputs and runtime

| Frozen reference | SHA-256 |
|---|---|
| Uploaded scheduled-390 teacher | `6a630544a68bb6b7db94b37ab205108937d15857520aa3fa7b42aadf38f383ee` |
| Reproduced iteration-404 incumbent | `c25fbc3f5e535f14283c10385964b7a086098185dec7fef3cec9d46c8d56c44a` |

Both hashes were verified and separate copies frozen before execution. [Input identities](../../runs/gnn-ppo-challenger/20261021-preflight/inputs.json) include the approved plan and lockfile. The locked native revision is `7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`; the measured accelerator runtime is Torch `2.14.1+cu130` on eight H100s. No installed simulator code was modified.

[Ordinary configuration](../../configs/training/gnn_ppo_challenger.yaml) preserves the requested global environment count 32, eight ranks, four environments per rank, 545-day training horizon, 128-day rollout, and four optimization passes. Full evaluation groups contain 32 environments and run for 180 warmup plus 365 measured days. The final 125 measured days are reported separately.

## Registration and leakage controls

[Exact group lists](../../runs/gnn-ppo-challenger/20261021-preflight/registration/groups.json) and [RNG identities](../../runs/gnn-ppo-challenger/20261021-preflight/registration/rng.json) were frozen after a [collision audit](../../runs/gnn-ppo-challenger/20261021-preflight/registration/collision-audit.json) of retained JSON, JSONL, and YAML evidence. Binary trajectory contents were not exhaustively searched. Native version-4 group and named stream seeds were derived through public APIs; rank-local training groups and complete evaluation groups are distinct execution contexts.

Distillation collects 128 training and 128 validation episodes in four native groups per partition: three deterministic teacher groups and one stochastic group. Collection-stage registration records actual GPU ownership and teacher-sampling seeds before sampling. No development, independent selection, or final trajectory enters gradients. Independent selection was opened only after the winning lineage completed iteration 404; final confirmation was opened only after the selected bundle and all identities were frozen.

## Validation and measured throughput

CPU checks cover arbitrary/duplicate SKU indexing, graph isolation, masks, dense/PyG outputs and gradients, pre-reset GAE, native state/RNG replay, two critic warmups and two actor smoke rollouts, bundle reload, and dependency-tamper rejection. An independent late-window check compares native counter differences with resetting only metrics at the same physical/RNG boundary. Saved model/Adam/shuffle/sampling/native-state continuation was also checked against uninterrupted CPU execution.

The completed eight-rank profile verified synchronized global KL stopping and a saved-batch update against a single-process FP32 reference. Maximum observed gradient and parameter-update differences were approximately `9.8e-7` and `4.1e-8`. Dense and PyG arbitrary-SKU output/gradient checks passed. The profile crossed the 545-day native boundary and evaluated whole native groups across the GPUs. These are numerical fixtures, not trained policies.

| Global SKU batch | Per-rank batch | Maximum steps per rollout | Measured collection + complete update |
|---:|---:|---:|---:|
| 8,192 | 1,024 | 4,000 | 51.684 s |
| 32,768 | 4,096 | 1,000 | 13.288 s |
| 65,536 | 8,192 | 500 | 7.420 s |

Dense was the fastest numerically validated backend. Larger batches improve sample throughput by reducing sequential optimizer work; they are not numerically equivalent optimization schedules. The timing fixture used zero optimizer learning rates while still executing feature assembly, frozen-reference inference, critic, backward, synchronization, clipping, and Adam kernels. Disposable constant initial quantity outputs avoided untrained positive feedback; no fixture initializes distillation or a pilot.

[Per-rank profiles and utilization](../../runs/gnn-ppo-challenger/20261021-preflight/profile-v3/) retain memory peaks, rank timing, host-observed collective completion latency, optimizer steps/second, and SKU exposures/second. Collective latency is not a claim of exclusive communication overhead. Utilization is diagnostic, never an acceptance gate.

## Budget and failure record

The ceiling is 128 allocated GPU-hours, one node/eight GPUs, and 512 CPU core-hours with at most 32 allocated CPUs. The final evaluation/reload reserve is at least eight GPU-hours. The [prospective complete-base forecast](../../runs/gnn-ppo-challenger/20261021-preflight/complete-base-forecast.json) includes 25% overhead, both required pilots, full validation, development/selection evaluations, worst-case selection of the slowest batch, and the final reserve: **73.531 GPU-hours**. Optional pilot C and a training extension require separate remaining-budget checks.

The initial sandbox failed before command execution. A CPU smoke caught an incorrect constant-field normalization scale; setting constant scales to one passed the rerun. The first distributed launch failed because `profile.py` shadowed Python's standard module; the entry point is now `benchmark.py`. A later profile failed when it switched to the teacher from an untrained fixture's off-distribution physical state; the corrected boundary check starts from fresh state. All failed attempts are retained and charged. None was a serious trained candidate.

Allocation probe 3033 used 17 seconds, failed profile 3034 used 25 seconds, failed profile 3035 used 126 seconds, and completed profile 3036 used 136 seconds, each on eight GPUs/32 CPUs: **0.675556 GPU-hours** before the parent allocation. Final accounting below includes parent fitting, all qualification attempts, pilots/continuation, evaluation, setup, idle allocation, failures, and local CPU checks.

The first main-continuation allocation stopped at iteration 94 because the implementation incorrectly applied the pilot-only three-consecutive-KL rejection rule to the main run. The native plan permits per-rollout KL truncation during the main run. This was a stage-control error: the saved model updates, optimizer, simulator and RNG states remained valid. [The recovery audit](../../runs/gnn-ppo-challenger/20261021-preflight/iteration-094-recovery-audit.json) verifies identical syntax trees for collection, the numerical update loop and DDP initialization, plus byte-identical numerical dependency files. [All eight saved ranks agree](../../runs/gnn-ppo-challenger/20261021-preflight/iteration-094-rank-audit.json). The rule was restricted to pilots and the same iteration-94 state was resumed, with no retraining, retuning, replayed rollouts, or new seed. The original interrupted status and artifacts remain intact. Its six KL-truncated rollouts were 61, 66, 84, 92, 93 and 94; earlier progress messages that described no KL stops incorrectly read only the current streak counter. The full learning curves are authoritative.

## Completed distilled parent

The single fixed fit completed 100,000 Adam updates at global batch 8,192: 819,200,000 training SKU-example exposures. Each partition contained 139,520,000 SKU examples from 128 native 545-day episodes. The 20 full validation passes evaluated every validation example. Global training permutations omit the final incomplete 2,048-example batch of each dataset pass; the omitted suffix changes with the registered permutation. Training normalization used one fixed 8,192-example training sample. The same registered calibration batch verified finite initial joint KL (102.432777); exact gate and conditional-quantity KL terms both retain coefficient one in natural units, with no validation-driven loss weighting. At 100,000 steps, semantic message-gate gradient norm was 0.258173; one-third of message gates were below 0.01 or above 0.99 throughout the logged checkpoints, consistent with the strong initial priority gate. This message-gate saturation is distinct from the post-wrapper residual diagnostic below. No architecture, distillation-rate, seed, or calibration search was performed.

The lowest-validation-KL checkpoint was step 100,000. Full-validation joint effective-distribution KL was **0.0327381**, deterministic gate disagreement **0.329883%**, conditional-quantity MAE **0.267243 units**, and decoded requested-quantity MAE **0.099899 units**. [Post-wrapper diagnostics](../../runs/gnn-ppo-challenger/20261021-preflight/parent-wrapper-diagnostics.json) separately retain raw versus effective locations, route KL contributions, decoding disagreement, and saturation. The fixed validation sample showed no residual saturation. [Checkpoint audit](../../runs/gnn-ppo-challenger/20261021-preflight/parent-audit.json) verifies all 20 checkpoints, the unchanged original imitation reference and spread, and optimizer counts.

Full validation also retained every route's gate KL, quantity KL, decoder disagreements and effective-location error. For the lowest-demand quartile, joint KL was 0.061408, gate disagreement 0.278756%, conditional-quantity MAE 0.396464 units, and decoded-request MAE 0.029783 units. The corresponding joint KLs for quartiles 2–4 were 0.026185, 0.016774 and 0.026586. [Full fidelity curves](../../runs/gnn-ppo-challenger/20261021-preflight/parent-v1/distillation/curves.json) preserve sums, counts, boundaries and route diagnostics; these correlated validation observations do not supply policy-quality confidence intervals.

This parent qualified against the teacher and native `(s,S)` on 512 primary-development episodes. It did not need the conditional 200,000-step extension or intercept calibration. These are **development results**, not final confirmation:

| Policy | Native mean cost | Fill (%) | Service (%) | Cost sample SD | Cost CVaR95 |
|---|---:|---:|---:|---:|---:|
| Distilled GNN parent | 15,874,326.154 | 99.096786 | 98.786340 | 80,115.465 | 16,039,212.538 |
| Uploaded PPO teacher | 15,875,293.254 | 99.096624 | 98.787584 | 79,806.199 | 16,039,526.923 |
| Reproduced PPO incumbent | 16,033,557.502 | 98.952507 | 98.702847 | 94,689.080 | 16,227,825.308 |
| Native `(s,S)` | 21,034,078.152 | 94.887444 | 95.801632 | 292,251.455 | 21,590,567.308 |

The parent's cost was 0.00609% below the teacher. Its aggregate fill/service differences were +0.000162/−0.001244 percentage points, and last-125-day differences were +0.000259/−0.001220 points. All parent-stage service gates passed with no zero-fill demanded pairs. However, its minimum mean pair fill was 95.171924%, versus 96.277525% for the reproduction. Slow-SKU retailer-2 and quartile-1 retailer-2 service also missed the reproduction's margin. The parent therefore qualified for PPO but did not automatically qualify as a production replacement.

[Native parent decomposition](../../runs/gnn-ppo-challenger/20261021-preflight/parent-native-summary.json) records mean holding cost 2,938,778.807, lost-sales penalty 1,375,415.260, fixed ordering 996,783.838, variable ordering zero, and shipping 10,563,348.045. It also includes startup, late-window, subgroup, and requested/realized route summaries. Native cumulative FP32 accounting and float64 detailed cost sums are reconciled with the recorded numerical tolerance; rounding can prevent exact equality of displayed component sums.

The actual common warmup then completed exactly 8,000 critic updates. [Its audit](../../runs/gnn-ppo-challenger/20261021-preflight/common-warmup-audit.json) confirms bitwise-identical eight-rank models, an unchanged parent actor/spread, and empty actor/spread Adam state before branching. The corrected eight-rank resume fixture matched uninterrupted model, Adam, native state, and RNG tensors exactly; [the audit](../../runs/gnn-ppo-challenger/20261021-preflight/eight-rank-resume-audit.json) preserves every rank's result.

## Bounded PPO pilot selection

All three permitted branches completed 20 actor rollouts from the identical iteration-2 warmup state. Each used actor/spread/critic learning rates `3e-5 / 3e-6 / 3e-4`. Pilot B was stable, so the conditional Pilot C used global batch 32,768 at the same rates; the reduced-rate branch was not used. Development was evaluated at iterations 12 and 22. No seed or additional architecture was tried.

| Pilot | Global / local SKU batch | Actor optimizer steps | Mean rollout/update (s) | Endpoint development cost | Decision |
|---|---:|---:|---:|---:|---|
| A | 8,192 / 1,024 | 72,002 | 44.755 | 15,867,380.230 | Qualified; slower than C |
| B | 65,536 / 8,192 | 9,501 | 7.152 | 15,917,597.721 | Qualified; 0.3165% above the lowest cost, outside 0.25% window |
| C | 32,768 / 4,096 | 20,000 | 13.475 | 15,881,035.994 | Selected; within 0.25% window and fastest eligible |

Pilot A stopped updates on joint KL at iterations 3 and 4; B did so at iteration 3; C had no KL stops. None hit the rejection rule of three consecutive KL-stopped rollouts. The original pilot logs retain stop flags and accepted-minibatch mean KL, but not the numerical KL value of the rejected minibatch. The continuation additionally records that value. All three endpoints passed their stage-specific native cost/service gates. C still missed production service against the reproduced incumbent at its pilot endpoint; those margins remain mandatory for production checkpoint selection.

[Pilot selection](../../runs/gnn-ppo-challenger/20261021-preflight/pilots-v1/pilots/selection.json), [work counts](../../runs/gnn-ppo-challenger/20261021-preflight/pilots-summary.json), and [eight-rank endpoint audit](../../runs/gnn-ppo-challenger/20261021-preflight/pilot-C-rank-audit.json) preserve the decision and saved-state identity. A and B remain tuning evidence only. Their checkpoints cannot enter independent selection.

Each pilot collected 163,840,000 SKU transitions. A, B, and C made 589,840,384, 622,657,536, and 655,360,000 optimization sample exposures, respectively; these are repeated optimization exposures, not independent new trajectories. Common warmup work is counted once. The full tuning allocation, including warmup, setup, evaluations, and idle time, lasted **1,627 seconds = 3.61556 GPU-hours** against the 16 GPU-hour ceiling.

C delivered 2.432 million SKU sample exposures per second including collection/update, with mean sampled GPU utilization 57.53% across eight devices during those windows. Its 20,000 actor steps are separate from the 8,000 common critic steps. Its measured endpoint state, optimizer, simulator, sampling/shuffle RNGs, and remaining group lists initialize the single continuation. [The renewed forecast](../../runs/gnn-ppo-challenger/20261021-preflight/continuation-forecast.json) includes 25% overhead, selection and the eight GPU-hour final reserve: **33.9511 GPU-hours total**, including 7.38444 GPU-hours already allocated.

The new graph actor has 41,269 parameters, its learned spread has 12, the immutable original MLP reference has 234,776, and the training-only critic has 228,865. The deployable policy therefore retains an MLP reference dependency alongside its GNN actor. It does not query the current PPO teacher online or ensemble the pilot branches.

## Completed PPO lineage and checkpoint eligibility

The selected C lineage completed iteration 404: two critic-only warmups plus **402 actor rollouts**, 338,249 actor optimizer steps and 8,000 warmup steps. It collected 3,293,184,000 actor SKU transitions and made 11,083,743,232 actor optimization exposures. These counts include selected pilot C once and exclude rejected A/B; the separate pilot records retain their compute. [The complete work ledger](../../runs/gnn-ppo-challenger/20261021-preflight/selected-lineage-work.json) verifies that the resumed learning-curve prefix is unchanged. [The final eight-rank audit](../../runs/gnn-ppo-challenger/20261021-preflight/iteration-404-rank-audit.json) confirms bitwise agreement of model, Adam and global shuffle state.

There were **97 KL-truncated actor rollouts**, with a longest streak of five. Each stopped further updates at the shared analytical joint-KL threshold 0.02; subsequent main-run rollouts remained permitted. This is a material learning diagnostic. It does not invalidate the saved numerical state, and it does not establish service safety. At iteration 404, all 1,000 permitted steps ran; mean accepted-minibatch joint KL was 0.00117327, clip fraction 0.0505617, and pre-clipping gradient norm 26.5269. Gradients were clipped at 0.5. Learned route spreads remained finite, approximately 0.1075–0.1132. Native collection-return critic MSE at that iteration was 0.026921 for slow SKUs and 0.020908/0.063612/0.135876/0.392516 across demand quartiles; these are training diagnostics, not evaluation success criteria.

During resumed iterations 95–404, measured collection/update averaged 10.730 seconds per rollout, 75.09 optimizer steps/second and 2.460 million SKU exposures/second. Per-device mean sampled utilization ranged 49.27–62.56%, below the aspirational 70–90%; maximum sampled memory was 8,323 MiB per GPU. Iteration 404 spent 0.885 seconds collecting and 12.038 seconds updating. This small graph workload remains predominantly update work with uneven utilization, and no eightfold speedup is claimed. [Time-aligned measurements](../../runs/gnn-ppo-challenger/20261021-preflight/continuation-recovery-summary.json) exclude evaluation/setup; allocated resource accounting includes them.

The first production-service-qualified checkpoint was iteration 53. Iterations 390 and 404 had attractive aggregate metrics but failed minimum mean retailer–SKU fill against the reproduced incumbent. At 404, this minimum was 94.977968%, versus 96.277525%, a 1.299557-point loss beyond the 0.5-point allowance. Its native development cost was 15,504,121.123, just 0.008967% below iteration 340, short of the required 0.5% improvement for an extension. Both extension gates therefore failed; **no iteration-804 extension ran**. [The recorded gate decision](../../runs/gnn-ppo-challenger/20261021-preflight/extension-decision.json) preserves the comparison.

The three lowest-cost development checkpoints satisfying every production service gate were frozen before independent selection:

| Iteration | Primary-development mean cost | Production service qualified |
|---:|---:|---|
| 356 | 15,505,114.367 | Yes |
| 340 | 15,505,511.531 | Yes |
| 374 | 15,507,865.129 | Yes |

The lower-cost but service-failing iterations 390/404 and the unselected A/B pilot checkpoints were ineligible. Independent selection used its separate 512 episodes and the unchanged two PPO references and native baseline. All three checkpoints passed service. Selection mean costs were 15,506,180.467 (356), 15,506,719.805 (340), and 15,509,226.367 (374), so iteration **356** won. Its weights were frozen before the final set was opened; no final result can change that choice.

## Fresh final confirmation

One frozen policy was evaluated once on the registered labels 33,000,000–33,001,023: **32 independent native groups of 32**, sharded whole across eight GPUs. Each episode retained its physical inventory, pipeline and RNG after 180 warmup days; metrics were reset for the next 365 measured days. Actual demand and lead-time stream hashes matched across all five arms. No selection or final episode entered training, and no policy was chosen or changed after this confirmation.

| Policy | Native mean cost | Fill (%) | Service (%) | Cost sample SD | Cost CVaR95 |
|---|---|---|---|---|---|
| Selected GNN-PPO (356) | 15,505,661.001 | 99.546626 | 99.290019 | 37,507.430 | 15,582,441.250 |
| Uploaded PPO teacher (390) | 15,876,778.850 | 99.095026 | 98.786104 | 79,324.074 | 16,037,806.962 |
| Reproduced PPO (404) | 16,035,660.517 | 98.950479 | 98.700707 | 94,125.842 | 16,229,238.019 |
| Native `(s,S)` | 21,049,794.346 | 94.875802 | 95.793356 | 300,032.623 | 21,652,942.769 |
| Pre-PPO GNN parent | 15,876,497.986 | 99.094697 | 98.784585 | 79,241.333 | 16,038,183.462 |

These are the new matched **final** results, not historical estimates. SD is the sample standard deviation across all 1,024 native episode costs; CVaR95 is the mean of the largest 52 costs. Shard SDs/CVaRs are never averaged. [Native final estimates and all paired intervals](../../runs/gnn-ppo-challenger/20261021-preflight/results.csv) retain full precision and provenance.

Uncertainty uses 10,000 paired bootstrap resamples of the **32 complete groups**, seed 42,400. A positive cost difference below means the comparator cost more than the selected policy. These intervals condition on the selected fitted seed and frozen policy; they do not quantify training-seed variability or establish architecture causality.

| Comparator | Cost reduction (%) | Mean saving | One-sided 95% lower | Paired two-sided 95% interval |
|---|---|---|---|---|
| Uploaded PPO teacher (390) | 2.337 | 371,117.849 | 368,474.907 | [367,953.084, 374,314.649] |
| Reproduced PPO (404) | 3.305 | 529,999.516 | 526,495.828 | [525,791.351, 534,185.574] |
| Native `(s,S)` | 26.338 | 5,544,133.345 | 5,529,496.655 | [5,526,698.950, 5,561,502.511] |
| Pre-PPO GNN parent | 2.336 | 370,836.985 | 368,115.245 | [367,598.919, 374,111.744] |

Both PPO comparisons exceed the 1% cost target and have positive lower confidence bounds. Aggregate and late service also pass the −0.1 percentage-point noninferiority threshold; the native baseline uses its separate −0.5-point margin. For the two PPO references:

| Comparator | Window | Fill gain (pp) | 95% lower | Service gain (pp) | 95% lower |
|---|---|---|---|---|---|
| Uploaded PPO teacher (390) | 365 measured days | 0.451600 | 0.449759 | 0.503915 | 0.502360 |
| Uploaded PPO teacher (390) | Last 125 days | 0.452281 | 0.449477 | 0.504735 | 0.502468 |
| Reproduced PPO (404) | 365 measured days | 0.596147 | 0.593718 | 0.589312 | 0.587452 |
| Reproduced PPO (404) | Last 125 days | 0.597931 | 0.594405 | 0.590673 | 0.588000 |

All 25 prespecified slow/quartile retailer and pooled subgroup comparisons passed the 0.5-point margins against both PPO incumbents. Every full-window subgroup fill and service gap was positive. The smallest fill gain was +0.152698 pp versus the teacher and +0.133207 pp versus the reproduction (both quartile-2 retailer-2). The smallest service gains were +0.111480 pp versus the teacher (quartile-1 retailer-0) and +0.061984 pp versus the reproduction (quartile-1 retailer-2). Retailer indices correspond to native `retailer_0` through `retailer_3`, network nodes 6–9.

| Training-defined cohort | Fill (%) | Service (%) | Late fill (%) | Late service (%) |
|---|---|---|---|---|
| slow | 97.965857 | 99.267794 | 97.964318 | 99.267408 |
| quartile-1 | 97.974755 | 99.303894 | 97.975756 | 99.303914 |
| quartile-2 | 99.301754 | 99.222846 | 99.301116 | 99.222251 |
| quartile-3 | 99.512972 | 99.283184 | 99.512297 | 99.282528 |
| quartile-4 | 99.670571 | 99.350153 | 99.670829 | 99.350307 |

[All retailer/cohort rates and native route flows](../../runs/gnn-ppo-challenger/20261021-preflight/results.csv) include the late window as a diagnostic. Cohort fill uses native demanded and lost units, while service uses native stockout counters; they are not interchangeable measures. No groups were selected after reading final results.

Minimum mean demanded retailer–SKU pair fill was **96.537057%** for the selected policy, versus 95.358659% for the teacher, 96.315427% for the reproduction, 92.790620% for `(s,S)`, and 95.040705% for its parent. There were **zero** persistently zero-fill demanded pairs and **zero** zero-fill demanded episode/pairs in the selected policy, hence no newly zero-fill pair against either incumbent. This repairs the parent-stage weak-pair deficit on these fresh streams. These are point gates; no unregistered pairwise confidence claim is made.

The selected policy's startup-180-day mean cost/fill/service were 7,703,486.543 / 99.539150% / 99.260382%. Its last-125-measured-day values were 5,310,098.224 / 99.546551% / 99.289750%. Startup and late costs cover different durations and are not annual-cost estimates.

## Native cost explanation and action behavior

| Policy | Holding | Lost-sales penalty | Fixed ordering | Variable ordering | Shipping |
|---|---|---|---|---|---|
| Selected GNN-PPO (356) | 3,238,754.686 | 690,380.409 | 965,533.595 | 0.000 | 10,610,992.270 |
| Uploaded PPO teacher (390) | 2,938,805.352 | 1,378,060.314 | 996,822.658 | 0.000 | 10,563,090.223 |
| Reproduced PPO (404) | 2,897,374.195 | 1,598,171.901 | 991,893.292 | 0.000 | 10,548,220.903 |
| Native `(s,S)` | 2,388,716.990 | 7,802,936.922 | 745,015.134 | 0.000 | 10,113,125.039 |
| Pre-PPO GNN parent | 2,938,323.882 | 1,378,561.173 | 996,741.524 | 0.000 | 10,562,871.673 |

Relative to the teacher, the selected policy reduced lost-sales penalties by 687,679.905 and fixed ordering by 31,289.063, while increasing holding by 299,949.333 and shipping by 47,902.047. The net reduction supports the proposed inventory/service tradeoff: more stock and fulfilled flow offset stockout costs. It does not isolate a causal architectural effect. Native FP32 accumulated total cost and component sums differ slightly through rounding; authoritative total-cost metrics remain unchanged.

Deterministic final decoding used the six primary canonical routes; alternate routes 1/3/5/7/9/11 requested zero units. Their stochastic training exploration remained part of the retained distribution. Native feasibility constrained some retailer-bound primary requests, as shown below. Values are mean totals per 365-day episode, aggregated from actual native transitions.

| Canonical route | Requested units | Realized units | Active SKU-days | Constrained SKU-days |
|---|---|---|---|---|
| 0 | 6,250,613.666 | 6,250,613.666 | 83,860.576 | 0.000 |
| 2 | 8,907,919.014 | 8,907,919.014 | 101,999.394 | 0.000 |
| 4 | 2,980,849.354 | 2,841,549.000 | 274,839.421 | 18,563.121 |
| 6 | 3,576,753.592 | 3,409,059.802 | 288,094.135 | 19,597.775 |
| 8 | 4,340,292.401 | 4,170,183.416 | 315,235.871 | 19,220.895 |
| 10 | 4,933,186.399 | 4,737,836.885 | 349,218.417 | 20,358.815 |

Training curves retain stochastic route requests/acceptances and cohort critic errors separately from these deterministic final flows. Smooth loss, favorable utilization, or attractive aggregate cost alone would not satisfy the service gates; iterations 390 and 404 demonstrate that distinction.

## Final allocated resource accounting

| Allocation | Attempt | Scheduler state | Allocated seconds | GPU-hours |
|---|---|---|---|---|
| 3033 | allocation-probe | COMPLETED | 17 | 0.037778 |
| 3034 | profile-v1 | FAILED | 25 | 0.055556 |
| 3035 | profile-v2 | FAILED | 126 | 0.280000 |
| 3036 | profile-v3 | COMPLETED | 136 | 0.302222 |
| 3037 | parent-v1 | COMPLETED | 1081 | 2.402222 |
| 3040 | qualification-v1 | COMPLETED | 92 | 0.204444 |
| 3041 | ppo-smoke-v1 | FAILED | 110 | 0.244444 |
| 3042 | ppo-smoke-v2 | COMPLETED | 109 | 0.242222 |
| 3043 | pilots-v1 | COMPLETED | 1627 | 3.615556 |
| 3044 | continuation-v1 | COMPLETED | 1023 | 2.273333 |
| 3047 | recovery-v1 | COMPLETED | 3788 | 8.417778 |
| 3052 | confirmation-v1 | COMPLETED | 450 | 1.000000 |

Total allocation was **8,584 seconds = 2.384444 eight-GPU node-hours = 19.075556 GPU-hours**, all on the same physical node, with 32 allocated CPU cores. Cluster allocation consumed **76.302222 CPU core-hours**. The entire workspace's cumulative CPU usage at accounting time was 16.777475 core-hours, including work before/outside this experiment. Adding that conservative upper bound yields **93.079697 CPU core-hours**, below 512. A further one-core-hour closeout allowance covers report rendering and final integrity reads, also far below the ceiling. It is an allowance, not fabricated measured consumption.

The 1,627-second pilot phase used 0.451944 node-hours, below its hard two-hour cap. Correctness/profile allocations, including failed attempts and eight-rank resume checks, used 623 seconds, below one node-hour. Parent collection/fitting/qualification used 1,173 seconds; main continuation and its same-state recovery used 4,811 seconds. Selection/final/reload retained the prospective eight-GPU-hour final reserve and finished within its bounded allocation. Every failed or idle allocated second is charged; unrelated cluster jobs are excluded.

[Scheduler records](../../runs/gnn-ppo-challenger/20261021-preflight/allocations-final.psv), [resource ledger](../../runs/gnn-ppo-challenger/20261021-preflight/README.md), and [all attempts](../../runs/gnn-ppo-challenger/20261021-preflight/attempts.json) are retained. Scheduler success for the first continuation does not hide its scientific interruption at 94. Local transfer/packaging failures, the unavailable `rsync` fallback to `scp`, and numerical fixture failures are documented without relabelling them as successful scientific runs. No second node, new seed, extra pilot, or retraining after a correctness-invalidated serious run was used.

## Execution and reproducibility

All Python execution used the existing locked `uv` environment. No installed simulator was patched. The exact accelerator launch commands, allocation limits, and source files are retained in the run's immutable source archives and execution scripts; infrastructure-specific paths remain in that generated evidence. The ordinary experiment contract is [the configuration](../../configs/training/gnn_ppo_challenger.yaml).

| Tier | Portable entry points | Evidence / actual launch record |
|---|---|---|
| Registration and CPU numerical checks | `register.py`, `check.py`, `smoke.py`, `check_resume.py`, `check_evaluation.py`, `check_late.py` | Run registration, CPU checks/smokes, independent late-window and resume checks |
| Eight-rank profile | `benchmark.py` | `profile-v3`, `profile-source-v3.tgz`, `profile-v3.sh` |
| Teacher collection and fixed distillation | `dataset.py`, `fit.py` | `parent.sh`, `parent-source-v1.tgz`, dataset and fit completion manifests |
| Parent qualification | `qualify_parent.py` | `qualification.sh`, `qualification-v1/qualification/selection.json` |
| Common warmup and bounded pilots | `ppo_run.py`, `select_pilot.py` | `pilots-v1/pilots/commands.json`, `selection.json`, `pilot-source-v1.tgz` |
| Selected continuation and state recovery | `ppo_run.py` | `continuation-command.json`, `recovery-command.json`, both forecasts and source archives |
| Independent selection / final / reload | `confirm.py`, `uncertainty.py`, `audit_bundle.py`, `reload_probe.py` | Frozen selection, final native records, `confirmation-v1/confirmation/commands.json`, and `reload-verification.json` |

A CPU validation command matching the recorded configuration is:

```bash
uv run --frozen python src/gnn-ppo-challenger/check.py \
  --teacher runs/gnn-ppo-challenger/20261021-preflight/frozen/teacher \
  --output runs/gnn-ppo-challenger/new-cpu-check
```

Full fitting uses `uv run --frozen python -m torch.distributed.run --standalone --nproc-per-node=8` followed by the corresponding entry point and recorded arguments. Set `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Use fresh output directories; completed evidence is never an overwrite target. The registered source dataset and group definitions are reused for reproduction rather than silently reassigning seed labels. `--max-seconds` and allocation ceilings bound every accelerator phase.

Model seed is 42; critic initialization is 42,001; rank-local policy sampling seeds are 42,100–42,107; shared global shuffling uses 42,200. Distillation permutations use 42,300 plus epoch; the normalization sample uses 42,301; the fixed post-wrapper diagnostic sample uses 42,302. Teacher collection samples use 42,500 plus collection rank, registered before sampling. Bootstrap seed is 42,400 with 10,000 paired complete-group resamples. Original registration describes validation group indices 0–3; the collection-stage files record their actual simultaneous GPU owners 4–7 before data generation. The ordered labels, native group seeds, and streams are retained without regrouping.

The selected deployment package includes its scenario catalog, original immutable imitation-reference tensors, inference source files, and locked dependency specifications. Its own loader rejects changed declared dependencies. The [packaging check](../../runs/gnn-ppo-challenger/20261021-preflight/packaging-check-v2/checks.json) verified exact CPU actions with the embedded scenario and rejected a changed lockfile. Full policy-quality evaluation and the final relocated trajectory proof use the declared H100 runtime; CPU checks do not establish cross-device equality of native stochastic streams.

Large raw training states and native tensors are retained as links to their original shared-storage artifacts, with per-directory `artifact-locations.json` records. The frozen input and retained-parent inference bundles are complete local copies; the final selected inference package is also copied in full. Raw training evidence is not implicitly included in that small inference package.

## Selected portable bundle and verified reload

The selected checkpoint is iteration **356**, from pilot C: 354 actor rollouts, 296,276 actor optimizer steps plus 8,000 common critic steps, and 9,708,371,968 actor optimization exposures. Training continued through the required 404 budget before selection; subsequent checkpoints are retained as evidence and do not alter the selected bundle.

| Artifact | SHA-256 |
|---|---|
| Selected policy tensors | `d145ad853b0a9336fab954ff75ae3da1c95967038e69a5ca08894ad2e73fe367` |
| Complete selected bundle identity | `f245cd036a49ca759d996b88c3400468171449a28cddaef32c919abad05585b8` |
| Portable archive | `f4b970697cb4e1547ed49cc55189bb3c7108b3bf7a2d5625f2ba527af0b7c7f4` |
| Pre-PPO parent policy tensors | `350933a0b63c47b1bcada7e376401f665d0f9a7c498b99f0bee7d10ffb1e29ad` |
| Locked environment | `c38f77b0b3c729a5e0c060031a895b49be4f6ab997441dd82c8ca3b3993cbb2c` |
| Approved plan | `04a875e6b809bba40225aba08ba5961ba874e55cdc291ca82270c18341e0d897` |

The [selected folder](../../runs/gnn-ppo-challenger/20261021-preflight/confirmation-v1/confirmation/selection/selected-bundle/) and [archive](../../runs/gnn-ppo-challenger/20261021-preflight/selected-policy.tar.gz) contain genuine local files, with no external symlinks. `identity.json` hashes the source, tensors, graph manifest, normalization, scenario files and dependency specifications. The original frozen MLP imitation-reference tensors and transforms are embedded; the deployed policy does not need the teacher checkpoint, training repository, optimizer, saved training simulator state, or other pilot bundles. This remains one deployable GNN policy with the explicitly retained immutable reference dependency, not a pure-GNN-only runtime.

[Fresh-process relocation proof](../../runs/gnn-ppo-challenger/20261021-preflight/README.md) passed over one complete final native group: 32 environments and 545 days. Both the original-location copy and a deeply relocated copy imported their **own** inference source and embedded scenario. Every deterministic action and full pre-transition native inventory/pipeline/time-step trace had identical hashes. Every saved native KPI/route tensor and demand/lead stream matched final group 000 bitwise. This additional replay checked deployment identity; it was not another policy selection or independent final sample. It used the existing locked accelerator runtime, not a newly installed environment or a different device backend.

To load the unpacked archive on a compatible runtime:

```bash
tar -xzf selected-policy.tar.gz
cd gnn-ppo-policy
uv sync --frozen --no-install-project --project environment
uv run --no-sync --project environment python - <<'PY'
from pathlib import Path
from inventory_lab.config import load_scenario_components
from bundle import load

components = load_scenario_components(
    "retail_10n_2000sku_v1", catalog_root="catalog", device="cuda:0"
)
policy = load(Path("."), components)
# Use policy(native_state) as the deterministic native action adapter.
print(type(policy).__name__)
PY
```

The installation command is provided for portability; a fresh environment installation was not part of the replay claim. The actual executed launch arguments and source snapshots are retained in the run directory. [Final preservation audit](../../runs/gnn-ppo-challenger/20261021-preflight/preserved-inputs-final.json) verifies the original PPO source files, both frozen references, the approved plan and lockfile remain unchanged. Unrelated local changes and completed parent reports/artifacts were preserved.

## Outcome and metric handoff

**Confirmed accepted under the approved single-seed protocol.** The selected policy met cost and all service gates against both frozen PPO incumbents and the native baseline, while improving over its own pre-PPO parent. The appropriate conclusion is that this specific trained and selected policy improves this benchmark under the declared runtime. Bounded pilot and checkpoint selection used development information; no claim of seed robustness, general GNN superiority, or equal-compute advantage follows.

The [handoff](../../runs/gnn-ppo-challenger/20261021-preflight/README.md) records experiment `experiment-7393a6e3-4a6c-4229-8f95-f073bd577258` and Arena job `subagent-run-795dd6a3-9742-448c-a56e-6aa3905f49e9`. It contains only this policy's **fresh final** metrics under the current Arena keys:

```json
{
  "mean_total_cost": 15505661.000976562,
  "mean_fill_rate_percentage": 99.54662646050565,
  "mean_service_level_percentage": 99.29001899436116,
  "total_cost_std": 37507.430188276616,
  "cvar_95_total_cost": 15582441.25
}
```

Fill/service values are percentages; cost, sample SD and CVaR95 use native cost units for 365 measured days. The handoff links the exact native records, frozen bundle, bootstrap scope, resource ledger and reload proof. No teacher, development, smoke or historical score is substituted. Arena lifecycle state was not changed; that remains the manager's responsibility.
