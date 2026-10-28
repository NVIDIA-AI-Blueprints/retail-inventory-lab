# PPO: clean tech-blog reproduction

This experiment reproduces the uploaded per-SKU PPO recipe on `retail_10n_2000sku_v1`. The [2026-10-17 active assignment](../../plans/baseline-ppo.md) supersedes the earlier repair/no-retraining work. All new evidence is in [`20261017-techblog-reproduction`](../../runs/baseline-ppo/20261017-techblog-reproduction).

**Completed:** one faithful fresh retraining passed all original acceptance tests. The new frozen policy reduced mean cost **23.803280% versus native baseline**, with **98.953056% fill** and **98.703602% service** over 1,000 trajectories. Its mean cost is **0.998734% above the uploaded PPO**. Original-policy replay and independent relocated reload also passed. [New-policy metrics](../../runs/baseline-ppo/20261017-techblog-reproduction/results.csv) are separate from imported evidence.

## Question and implementation

Can a clean implementation of the original PPO algorithm recover the tech-blog cost and service improvement from exactly the same imitation initialization? The falsifiable target is the original final acceptance criteria; the achieved gap to the original point estimates is reported separately. This is one replication of a fixed recipe, not a hyperparameter search.

The mutation from the imitation parent is on-policy actor optimization, a fresh separate critic, learned bounded LogNormal spread, and the original alternate-route exploration/reference wrapper. The repair anchor is absent. Final PPO weights are replay targets only; they never initialize the new actor, critic, optimizer, or random streams.

The implementation is isolated in [`techblog/`](techblog). Existing shared APIs and historical PPO entry points remain available. `features.py` owns the original projection and imitation actor; `model.py` the distribution, critic, GAE, and Adam; `collector.py` native transitions and pre-reset successors; `learner.py` collection and updates; `artifacts.py` verified bundles; `train.py` bounded execution and development selection; `evaluation.py` matched native evaluation; and `analyze.py` final inference and service diagnostics. `check.py`, `replay.py`, and `reconstruct.py` provide reproducible verification.

The previous source, configurations, report, and plan were preserved before editing in [`preserved/`](../../runs/baseline-ppo/20261017-techblog-reproduction/preserved). The [historical report](../../runs/baseline-ppo/20261017-techblog-reproduction/preserved/ppo/README.md) retains the earlier 425-day, sigmoid-quantity, fixed-spread, large-minibatch and anchor-repair experiments. Those are separate historical results. No installed Inventory Lab package was edited.

## Authoritative inputs and initialization

Archives were checked for traversal, links, and special files before data-only extraction. Uploaded setup scripts were not executed. All eight files listed in the uploaded policy identity matched their SHA-256 values.

| Artifact | SHA-256 |
|---|---|
| `tech-blog.tgz` | `0afe33094fbdc4a82718d63b038d61ca13dae798ab2630cc35ce583cdea32b0a` |
| `ppo-selected-results.tar` | `ee5abb732dbaa472b4593da12d08eab83fb1ef972bed9011d443c107c84e875c` |
| Uploaded `scheduled-390/policy.pt` | `6a630544a68bb6b7db94b37ab205108937d15857520aa3fa7b42aadf38f383ee` |
| Original imitation `actor.pt`, seed 1103, epoch 20 | `d29abf52056f27ef70848058ef7b75427ccd986e394284ef462f718d3a7a4801` |
| Original bootstrap indices | `0ad625de73bdc8dfaa772ac406ade7ff4d57769cd84d37396e0774ec296226a1` |

The exact imitation artifact **was reconstructed** from the immutable uploaded `distribution.reference.*` tensors and projection, with `F=635` and seed 1103. Recreating module state dictionaries and original per-storage CUDA tags restored the serialization, including pickle memoization. The complete file hash matches the original identity. Early serialization attempts failed that check and were not accepted. The independent reconstruction CLI also produced the identical file. No missing input was required.

See [input manifest](../../runs/baseline-ppo/20261017-techblog-reproduction/inputs.json), [reconstruction evidence](../../runs/baseline-ppo/20261017-techblog-reproduction/initialization/reconstruction.json), and [independent CLI evidence](../../runs/baseline-ppo/20261017-techblog-reproduction/reconstructed-cli/reconstruction.json).

The upload used Inventory Lab revision `d0cf81c835f5c0790dddc4da099c04e6f6cc6785`; the locked existing environment uses `7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`. The [complete native-source diff](../../runs/baseline-ppo/20261017-techblog-reproduction/native-revision.diff) shows unchanged simulator arithmetic. `DynamicSSPolicy` was renamed to `BaselineSSPolicy`, with unchanged numerical operations. Every executable scenario input hash matches; only scenario README prose changed. Bundle checks enforce all scenario inputs while excluding Markdown documentation. The obsolete public policy name is adapted explicitly.

## Observation, action, and numerical contracts

The scenario has ten nodes, 2,000 SKUs, six nonsupplier decision destinations, twelve canonical routes per SKU, and 24,000 native action entries. Each SKU receives 635 features. Twelve dynamic columns contain its on-hand stock and total inbound pipeline at the six destinations. All inbound lanes and pipeline buckets are summed before either network sees them. Static columns retain the original configured demand moments, new-shipment lead distributions/support, route roles, costs, bounds, and absolute scales in the original order.

Neither network sees a clock, warmup/terminal flag, sampled delay, pipeline age, future draw, seed, history, or other-SKU dynamic state. The actor uses `635 → 256 → SiLU → 256 → SiLU`, with twelve gate logits and twelve quantity locations. The independent critic uses the same hidden widths and a single per-SKU value. Both retain the original frozen affine normalization.

Requests precede current native arrivals and map bijectively to eligible native actions; simulator constraints act afterward. The likelihood sums twelve Bernoulli terms and only active physical-unit LogNormal densities, including the quantity-scale Jacobian. PPO clips one joint ratio per SKU transition. Alternate gate probability is `0.99 * sigmoid(logit) + 0.005`. Its median is `max(1, 0.25 * destination_daily_mean) * exp(log(4) * tanh((location - frozen_reference_location) / log(4)))`. Twelve learned spreads are smoothly bounded to `[0.05, 0.30]`, initialized at 0.1.

The deployed decoder uses actual gate probability at least 0.5 and conditional medians. It has no action clipping, teacher fallback, stochastic deployment, or imitation penalty. Inventory Lab owns dynamics, demand, lead times, costs, constraints, and KPIs. Detailed costs use its public `CostModule.compute_detailed` and `actual_parameters` interfaces.

## Training recipe, selection, and stopping

| Setting | Reproduction |
|---|---|
| Episode / global environments / world size | 545 days / 32 / 1 |
| Rollout | 128 days; 4,096 environment transitions |
| Global minibatch | 8,192 independently shuffled SKU transitions |
| Epochs / full optimizer work | Four new permutations / 4,000 minibatches per iteration unless KL stops it |
| Iteration budget | 404 total, including two critic-only warmups and at most 402 actor iterations |
| Actor / spread / critic learning rates | 0.00003 / 0.000003 / 0.0003 |
| Adam / weight decay | Original parameter-group order / zero |
| Gamma / GAE lambda | 0.999 / 0.95 |
| Ratio clip / value coefficient | 0.1 / 0.5 |
| Gate / quantity entropy coefficient | 0.001 / zero |
| Gradient norm / mean joint SKU KL limit | 0.5 / 0.02 |
| Reward | Negative native network cost per SKU, divided by 100 CU |
| Advantage normalization | Whole-rollout RMS; no centering or per-SKU whitening |
| Actor / critic / sampling / shuffle seeds | 81001 / 81002 / 81003 / 81004 |
| Training labels | Consecutive ordered groups starting at 2,000,000 |

The collector captures final successor values before physical reset. Administrative episode cutoffs and ordinary rollout boundaries bootstrap; GAE recursion stops across resets. Only absorbing terminals suppress bootstrap. Training includes startup costs. Warmup masking is evaluation-only.

Selection uses labels 71000–71031. A trained, stable checkpoint is eligible when fill and service each stay within 0.1 percentage point of pristine imitation. Lowest native mean cost wins; earliest iteration breaks ties. The original fallback is retained and explicitly marked unsuitable if no checkpoint is eligible.

Original recorded validation iterations are retained: 3, 19, 36, 53, 71, 87, 105, 123, 141, 158, 174, 191, 208, 225, 241, 258, 274, 291, 307, 324, 340, 356, 374, 390, and final continuation 404. This replaces hardware-dependent ten-minute scheduling with recorded work counts. The six-check plateau rule begins at iteration 53, the original first landmark after 1,800 seconds. Three consecutive KL-stopped actor iterations, three scheduled service regressions over one percentage point, or the finite resource cap also stop training. Final-test results never feed back into selection.

Execution uses one H100, FP32 without autocast or TF32, deterministic Torch algorithms, four Torch threads, and explicit CUDA BLAS workspace configuration. The original used a GB300. The critic is newly generated with original seed 81002 on the current device; its original GB300 initialization bytes were not supplied. The same seeds do not establish identical critic bytes, sampling, shuffling, or arithmetic across GPU architectures. Matched-runtime parity does not imply bitwise equivalence between independent cross-hardware training runs.

## Completed training and frozen selection

The single fresh learner completed **404 iterations: two critic-only warmups and 402 actor iterations**. It collected **1,654,784 environment transitions / 3,309,568,000 SKU transitions**, using 3,040 ordered training labels from 2,000,000 through 2,003,039. Its eight KL-stopped iterations were 67, 68, 77, 83, 110, 203, 351, and 371. The original pre-update KL rule skipped 31,859 of the nominal 1,616,000 optimizer steps, leaving **1,584,141 executed steps**. There was no batch scaling or work-budget reset. Actor and spread Adam counters are 1,576,141; critic counters are 1,584,141.

The original development rule selected **iteration 404**, without fallback. On its 32 development trajectories it measured cost **16,026,457.46875 CU**, fill **98.95612355321646%**, and service **98.70453011244535%**. The [selection record](../../runs/baseline-ppo/20261017-techblog-reproduction/README.md) was frozen before the dependent final-evaluation jobs began. The inference [policy.pt](../../runs/baseline-ppo/20261017-techblog-reproduction/cluster-results/training/frozen/policy.pt) SHA-256 is **`c25fbc3f5e535f14283c10385964b7a086098185dec7fef3cec9d46c8d56c44a`**; its [bundle identity](../../runs/baseline-ppo/20261017-techblog-reproduction/cluster-results/training/frozen/identity.json) also verifies the bundled inference source.

The [completed-run audit](../../runs/baseline-ppo/20261017-techblog-reproduction/training-audit.json) independently recomputed eligibility and selection, checked disjoint training labels, verified every update counter, and matched the inference tensors to the selected trainer snapshot. Initial actor tensors exactly match the reconstructed imitation artifact; initial optimizer state is empty. All eight actor weight/bias tensors changed through training. The immutable reference, projection and normalization stayed exact, and all exported weights and selected optimizer tensors are finite. Every SKU/route received positive sampled support. Quantity gradients were positive in every reported class/route aggregate. Learned spreads range from **0.096471 to 0.105746**.

## Verification and measured replay

| Tier | Result |
|---|---|
| Initialization | Full original imitation file SHA-256 matched |
| CPU parity | Two environments × two steps; two warmups and one actor iteration; exact likelihoods, gradients, optimizer/state, cutoff/GAE and reload |
| CPU CLI evaluation | Two labels; two warmup + eight measured days; execution check only |
| Allocation probe | H100, Torch 2.14.1+cu130, expected locked native revision |
| Full-shape GPU parity | 32 environments × 128 steps; three iterations and 12,000 optimizer steps; original and clean tensors/optimizer/gradients exact |
| Uploaded development replay | 32 complete 180+365-day trajectories; native rows, 35 diagnostic/native tensors, and actual exogenous streams exact |

The reference checker loads explicitly selected reviewed numerical definitions, excluding archive setup and hardware/budget orchestration. Device allocation, CPU smoke shape, CPU Adam capture behavior, and current native names are recorded adapters. Arithmetic order, reductions, tensor keys, and RNG ownership are preserved.

Evidence: [CPU parity](../../runs/baseline-ppo/20261017-techblog-reproduction/cpu-final-parity/parity.json), [full-shape parity](../../runs/baseline-ppo/20261017-techblog-reproduction/gpu-parity/parity.json), and [development replay](../../runs/baseline-ppo/20261017-techblog-reproduction/development-replay/replay.json). The two-learner full-shape comparison peaked at 9,818,406,400 allocated GPU bytes.

The executed learner uses preserved `source-v3.tgz`; final evaluators use `source-v4.tgz`. The delivered [source manifest](../../runs/baseline-ppo/20261017-techblog-reproduction/source-manifest.json) hashes every portable source/configuration file and all three archives. The delivered source archive SHA-256 is `b3927382dc8b57dc85baf4620aff421404fb4b7b3569d222c2a0402b560797e0`. Changes after training submission add negative-input checks, relocated-loader provenance, a finite-budget guard, final analysis/audits, and remove inactive hooks. [Portable-source parity](../../runs/baseline-ppo/20261017-techblog-reproduction/portable-final-parity/parity.json) passed after the hook cleanup. The running source snapshot was never modified.

The newly executed **uploaded-policy development replay** measured cost **15,876,316.46875 CU**, fill **99.09474961459637%**, service **98.78645688295364%**, sample SD **89,831.59248676753 CU**, and CVaR95 **16,036,381 CU**. These equal the uploaded scheduled-390 development record. This verifies the imported policy, not retraining.

## Imported final reference claims

| Imported policy, 1,000 trajectories | Mean cost (CU) | Fill (%) | Service (%) | Sample cost SD | CVaR95 (CU) |
|---|---:|---:|---:|---:|---:|
| Uploaded PPO, scheduled-390 | 15,873,802.263 | 99.097372 | 98.788546 | 76,263.646 | 16,036,308.260 |
| Original imitation | 21,072,901.172 | 94.855745 | 95.389256 | 297,574.470 | 21,681,513.560 |
| Native baseline | 21,040,721.260 | 94.882408 | 95.799262 | 297,757.787 | 21,650,578.400 |

The uploaded PPO claim is 24.556758% lower cost versus the native baseline. None of these imported values is used as the new learner's metric handoff. The independently measured replay and new-model results follow below.

## Measured final results and reproduction gap

| Measured policy; 1,000 trajectories | Mean cost (CU) | Fill (%) | Service (%) | Sample cost SD | CVaR95 (CU) |
|---|---|---|---|---|---|
| New PPO, iteration 404 | 16,032,339.365 | 98.953056 | 98.703602 | 92,080.581 | 16,229,857.760 |
| Uploaded PPO, replayed | 15,873,802.263 | 99.097372 | 98.788546 | 76,263.646 | 16,036,308.260 |
| Pristine imitation, reevaluated | 21,072,901.172 | 94.855745 | 95.389256 | 297,574.470 | 21,681,513.560 |
| Native baseline, reevaluated | 21,040,721.260 | 94.882408 | 95.799262 | 297,757.787 | 21,650,578.400 |

The new learner reduced mean cost by **23.803280% versus the native baseline** and **23.919639% versus pristine imitation**. It passed all six original one-sided acceptance tests. These metrics come from the new frozen model, with no imported result substituted into its [results.csv](../../runs/baseline-ppo/20261017-techblog-reproduction/results.csv).

The uploaded-policy replay recovered the original mean cost, fill, service, and CVaR95 exactly at the recorded precision. Its sample SD differs by only **−5.82 × 10⁻¹¹ CU** from the imported value because of floating-point reduction. All 27 subgroup trajectory arrays, for all 1,000 trajectories of each uploaded-policy/parent/baseline replay, match the imported arrays within the declared float64 reduction tolerance: maximum discrepancies are **3.73 × 10⁻⁹ CU**, **zero fill difference**, and **1.43 × 10⁻¹⁴ service percentage points**. These are numerical replay results; the original subgroup arrays are not bitwise equal to CPU reductions. See [replay comparison](../../runs/baseline-ppo/20261017-techblog-reproduction/analysis/imported-subgroup-replay.json).

The freshly trained policy's mean cost is **158,537.102 CU / 0.998734% above** the uploaded PPO. Its fill is **0.144316 percentage point lower**, service **0.084944 point lower**, sample cost SD **15,816.935 CU higher**, and CVaR95 **193,549.500 CU higher**. Thus this run reproduces the algorithm and its accepted improvement over both comparators, with an approximate cross-hardware performance result. It does not reproduce the uploaded final weights or identical point estimates. Most of the observed cost gap is in fast SKUs (about 144,531 CU); slow-SKU attributed cost is about 2,006 CU lower than the uploaded policy. This locates the difference without identifying its cause. See [all measured gaps](../../runs/baseline-ppo/20261017-techblog-reproduction/results.csv).

### Paired uncertainty and unchanged acceptance

| New minus comparator: point [two-sided 95% interval] | Pristine imitation | Native baseline |
|---|---|---|
| Mean cost (CU) | -5,040,561.807 [-5,054,504.876, -5,027,193.072] | -5,008,381.895 [-5,022,216.916, -4,994,954.335] |
| Relative mean cost (%) | -23.919639 [-23.965450, -23.875055] | -23.803280 [-23.849018, -23.758484] |
| Fill (percentage points) | 4.097311 [4.088053, 4.106950] | 4.070648 [4.061308, 4.080290] |
| Service (percentage points) | 3.314346 [3.308320, 3.320529] | 2.904340 [2.898802, 2.910038] |
| Sample cost SD (CU) | -205,493.889 [-215,838.809, -194,900.487] | -205,677.207 [-216,075.660, -195,198.428] |
| CVaR95 (CU) | -5,451,655.800 [-5,479,811.420, -5,421,543.115] | -5,420,720.640 [-5,449,793.417, -5,392,069.541] |

The following are the one-sided 95% endpoints used for the six original tests. Cost thresholds are −1% against imitation and zero against native baseline; both service thresholds are −0.1 percentage point.

| Comparator | Relative cost upper bound (%) | Fill lower bound (pp) | Service lower bound (pp) | Original criteria |
|---|---|---|---|---|
| Pristine imitation, reevaluated | -23.882394 | 4.089412 | 3.309274 | Pass all three |
| Native baseline, reevaluated | -23.766053 | 4.062758 | 2.899682 | Pass all three |

All intervals reuse the exact uploaded 10,000 paired whole-trajectory resamples. They are marginal intervals, conditional on this one trained model; they do not estimate training-seed variation or provide familywise confidence. The [full intervals](../../runs/baseline-ppo/20261017-techblog-reproduction/results.csv) and [criterion results](../../runs/baseline-ppo/20261017-techblog-reproduction/results.csv) retain full precision.

### Native cost and behavior decomposition

| Native mean component (CU) | New PPO | Uploaded PPO replay | Pristine imitation | Native baseline |
|---|---|---|---|---|
| Holding | 2,897,410.013 | 2,938,890.652 | 2,385,047.936 | 2,388,600.138 |
| Lost-sales penalty | 1,594,294.821 | 1,374,530.089 | 7,833,711.600 | 7,793,109.368 |
| Fixed ordering | 991,928.703 | 996,862.653 | 743,044.366 | 745,052.031 |
| Variable ordering | 0.000 | 0.000 | 0.000 | 0.000 |
| Shipping | 10,548,705.798 | 10,563,518.890 | 10,111,097.496 | 10,113,959.553 |

The measured savings primarily come from lower lost-sales penalties, while holding, fixed-ordering, and shipping costs increase against both comparators. Mean network on-hand inventory is **387,513 units** for the new PPO versus **337,611** for baseline; mean pipeline inventory is **414,936 versus 397,856 units**. The new policy realizes about **4,012 alternate-route units per trajectory**, compared with **954** for the uploaded policy and zero for either comparator. These are observed associations, not an isolated causal ablation. [Behavior evidence](../../runs/baseline-ppo/20261017-techblog-reproduction/analysis/behavior.json) includes all routes and SKU classes.

Native KPI totals are authoritative. Native component means sum to 0.029125 CU below the new total; the largest per-trajectory detailed-attribution discrepancy is 13.551973 CU for the new model and 23.408052 CU across all four policies. Every trajectory passed the original `rtol=2e-6`, `atol=0.001 CU` checks. These small differences come from float32 native accumulation versus float64 attribution reductions, and are retained rather than forced to zero.

### Slow-SKU and demanded-pair service

| 600 slow SKUs across four retailers | Attributed mean cost (CU) | Fill (%) | Service (%) | Mean lost units |
|---|---|---|---|---|
| New PPO, iteration 404 | 842,911.995 | 97.570648 | 99.139609 | 11,705.205 |
| Uploaded PPO, replayed | 844,918.446 | 97.320693 | 99.043783 | 12,909.551 |
| Pristine imitation, reevaluated | 884,245.997 | 96.145274 | 98.663297 | 18,572.974 |
| Native baseline, reevaluated | 879,681.462 | 96.310490 | 99.018338 | 17,776.925 |

For slow SKUs, new-minus-baseline fill is **+1.260158 pp**, with marginal two-sided 95% interval **[1.258106, 1.262163]**; service is **+0.121271 pp**, interval **[0.120713, 0.121825]**. Every one of the original 27 overlapping groups passes the descriptive −0.5 pp preservation flag against both comparators. Group intervals are unadjusted for multiplicity; [all subgroup results](../../runs/baseline-ppo/20261017-techblog-reproduction/results.csv) and per-trajectory values are retained.

| Measured policy | Minimum mean pair fill (%) | Minimum single episode/pair fill (%) | Zero-fill episode/pairs | Mean pairs below 90% |
|---|---|---|---|---|
| New PPO, iteration 404 | 96.439245 | 75.669396 | 0 | 0 |
| Uploaded PPO, replayed | 95.381808 | 74.810135 | 0 | 0 |
| Pristine imitation, reevaluated | 92.772712 | 76.529872 | 0 | 0 |
| Native baseline, reevaluated | 92.760605 | 73.333335 | 0 | 0 |

Every policy covers **8,000 demanded retailer/SKU pairs and 8,000,000 demanded episode/pairs**, with no zero-demand episode/pairs, zero mean-fill pairs, or zero-fill episode/pairs. For the new policy, no pair loses more than five percentage points against any comparator. Some pair means decline: **33 pairs lose more than 0.5 pp versus imitation**, **110 versus baseline**, and **200 versus uploaded PPO**. The worst differences are −1.189508, −1.949343, and −0.777379 pp, respectively. The minimum individual episode/pair fill of **75.669396%** shows that good mean-pair service is not a per-episode guarantee. These diagnostics were not extra selection gates; see [pair evidence](../../runs/baseline-ppo/20261017-techblog-reproduction/analysis/pair-service.json).

### Independent relocation and evidence retention

The relocated inference bundle ran in a fresh process, on a separate allocated GPU, from a different working directory using its own bundled loader. It reproduced **all 1,000 native episode rows and 36 saved tensors exactly**, with identical actual demand/lead hashes and the same frozen policy SHA-256. [Relocation evidence](../../runs/baseline-ppo/20261017-techblog-reproduction/README.md) records the executed loader path. All five evaluations matched one another in executable scenario hashes, native revision, Torch/Python versions, and GPU type, and used the original 180+365-day protocol and ordered groups.

The [local evidence manifest](../../runs/baseline-ppo/20261017-techblog-reproduction/cluster-results/manifest.json) verifies **483 copied files** by SHA-256. Trainer snapshots use lossless gzip compression with decompressed-byte identity checks; inference bundles and evaluation details retain their original bytes. Executed [final commands](../../runs/baseline-ppo/20261017-techblog-reproduction/README.md), labels, full training curves, development records, raw native diagnostics, source snapshots, and logs are preserved. [Shared-consumer preservation](../../runs/baseline-ppo/20261017-techblog-reproduction/shared-consumer-preservation-final.json) confirms that existing PPO and shared source files remained unchanged apart from this requested report.

## Final evaluation and acceptance

Each frozen policy receives 1,000 matched labels 80000–80999, ordered groups of 32 plus a final eight, and 180 warmup + 365 measured days. Metric reset preserves physical inventory, pipeline, clock, and RNG state. These original test streams are reproduction data, not a newly unseen holdout.

The new frozen policy, uploaded policy, pristine imitation, and native baseline are evaluated anew. A separately relocated new bundle is evaluated in a fresh process with its own loader and a different working directory. All native rows and saved tensors must match. Comparisons check actual demand/lead hashes, ordered groups, scenario identity, complete measured-step counts, and detailed/native cost reconciliation (`rtol=2e-6`, `atol=0.001 CU`). Native float32 KPI accumulation remains reporting truth; attribution uses float64 reductions and records rounding differences.

The original hash-verified 10,000 paired whole-trajectory bootstrap index rows are reused. Each resample recomputes the ratio of cost means. Intervals are marginal, with no familywise confidence claim. Unchanged one-sided 95% acceptance criteria are:

- Relative mean-cost upper bound at most −1% against imitation.
- Relative mean-cost upper bound at most zero against native baseline.
- Fill and service difference lower bounds at least −0.1 percentage point against each comparator.

The original 27 overlapping class/store/region groups and retailer/SKU pair diagnostics are descriptive. Sub-90% pair means, zero pairs, and pair losses do not introduce the previous repair experiment's thresholds as selection gates. Demand coverage and individual episode-pair zeros are reported separately from pair means.

## Commands and portability

Use the existing locked `uv` environment from the repository root, with fresh output directories. `INITIAL` is the reconstructed original imitation directory; `UPLOADED_BUNDLE` and `ORIGINAL_SOURCE` refer to the safely extracted inputs; `BUNDLE` is an explicitly frozen inference bundle.

```bash
uv run --frozen python src/ppo/techblog/reconstruct.py --uploaded-bundle "$UPLOADED_BUNDLE" --output "$INITIAL"
uv run --frozen python src/ppo/techblog/check.py --original-source "$ORIGINAL_SOURCE" --initial "$INITIAL" --uploaded-bundle "$UPLOADED_BUNDLE" --output runs/ppo-parity --device cpu
CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --frozen python src/ppo/techblog/check.py --original-source "$ORIGINAL_SOURCE" --initial "$INITIAL" --uploaded-bundle "$UPLOADED_BUNDLE" --output runs/ppo-gpu-parity --device cuda --full-shape
CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --frozen python src/ppo/techblog/train.py --config configs/training/retail2000_ppo_techblog.yaml --initial "$INITIAL" --evaluation configs/evaluation/retail2000_ppo_techblog_development.yaml --output runs/ppo-training --max-seconds 16000
CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --frozen python src/ppo/techblog/evaluate.py --policy bundle --checkpoint "$BUNDLE" --device cuda --evaluation configs/evaluation/retail2000_ppo_techblog_test.yaml --output runs/ppo-final
```

Use `--policy imitation --checkpoint "$INITIAL"` for the parent and `--policy baseline` for the native comparator. Final analysis takes the five evaluation directories, frozen selection record, and uploaded bootstrap file. Exact executed commands, source snapshots, versions, configurations, labels, logs, and scheduler records are retained in evidence; site-specific launchers are kept out of the portable example API.

After completion, `TRAINING` is the training output directory and `EVALUATIONS` contains `new`, `uploaded`, `imitation`, `baseline`, and `relocated` evaluation directories. `COMPARISON` points to the uploaded comparison evidence. These checks audit the existing run without updating the learner:

```bash
uv run --frozen python src/ppo/techblog/verify_run.py --training "$TRAINING" --initial "$INITIAL" --output runs/ppo-training-audit.json
uv run --frozen python src/ppo/techblog/analyze.py --evaluations "$EVALUATIONS" --selection "$TRAINING/selection.json" --bootstrap-indices "$COMPARISON/bootstrap_indices.pt" --imported-subgroups "$COMPARISON/subgroup_trajectory_values.pt" --output runs/ppo-analysis
```

## Resource use, failures, and limits

The full-shape profile measured 1.094 seconds for collection and 24.485 seconds for the first actor update; warmup updates took 7.5–7.9 seconds. A 32-trajectory full replay took 4.840 seconds. The prospective [resource plan](../../runs/baseline-ppo/20261017-techblog-reproduction/resource-plan.json) permits one final learner, 4.5 allocated GPU-hours for it, 1.5 GPU-hours for preflight, and two GPU-hours for evaluation/analysis: eight GPU-hours total. PPO's eight-GPU concurrency allowance does not alter global batches or optimizer work. Final evaluations use at most four simultaneous GPUs.

Measured [scheduler accounting](../../runs/baseline-ppo/20261017-techblog-reproduction/resource-accounting.json):

| Phase | Completed allocations | Allocated GPU-hours |
|---|---|---|
| Probe, full-shape parity, development replay | 2759–2761 | 0.046389 |
| One fresh learner | 2762 | 2.763611 |
| Five final evaluations, including relocation | 2763_0–2763_4 | 0.226389 |
| Total | Nine, all completed with exit 0 | 3.036389 |

The learner's active time was **9,926.688 seconds**; its allocation lasted **9,949 seconds (2 h 45 min 49 s)**. Peak allocated Torch CUDA memory was **6,639,919,616 bytes**. The last evaluation completed after selection; all final jobs respected the training-success dependency. Maximum PPO concurrency was four GPUs, within the authorized eight-GPU ceiling. Final analysis ran on CPU. Total allocated GPU time was **3.036389 hours**, within the prospective eight-hour cap. No failed training allocation, second final learner, budget reset, or final-test tuning occurred.

Local sandbox startup failed before reads; approved unsandboxed execution was used. Shared-storage local writes and `rsync` were unavailable, so inspected source archives were transferred over the configured SSH connection. These infrastructure issues changed neither algorithm nor native package. Failed initial serialization attempts were retained as investigation and never used for training.

This is one model seed and one scenario. H100 hardware, the native policy's public-name change, and iteration-based scheduling are declared deviations. The source checks and replay evidence establish the implemented contracts, while the measured gap remains unexplained by a controlled cross-hardware ablation. The original test labels are reproduction data, and bootstrap intervals condition on this single trained model. Generalization to other scenarios, demand regimes, training seeds, or individual episodes has not been established.

The completed handoff is **iteration 404**, SHA-256 **`c25fbc3f5e535f14283c10385964b7a086098185dec7fef3cec9d46c8d56c44a`**, with the [new-only metric file](../../runs/baseline-ppo/20261017-techblog-reproduction/results.csv), [metric provenance](../../runs/baseline-ppo/20261017-techblog-reproduction/README.md), [current Arena catalog snapshot](../../runs/baseline-ppo/20261017-techblog-reproduction/metric-catalog.json), and [handoff manifest](../../runs/baseline-ppo/20261017-techblog-reproduction/README.md). It qualifies under the source's original criteria on this fixed protocol. The approximately 1% cost gap to the uploaded PPO remains part of the result; no subsequent selection or tuning used final-test outcomes.
