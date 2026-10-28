# Literature review: fixed retailer inventory rules with upstream reinforcement learning

Prepared 2026-10-25 for [the hybrid experiment plan](hybrid-retailer-ss-upstream-ppo.md).
This is a targeted review of primary research, not a systematic or exhaustive
survey. Paper findings and the proposed experiment's design choices are separated
below. No reviewed paper establishes the optimality or expected cost reduction
of this exact 10-node, 2,000-SKU hybrid.

## Most relevant evidence

| Reference | Verified finding | Implication for this experiment | Transfer limitation |
|---|---|---|---|
| Oroojlooyjadid, Nazari, Snyder and Takáč (2022), *A Deep Q-Network for the Beer Game: Deep Reinforcement Learning for Inventory Optimization*, M&SOM 24(1), 285–304. [Author manuscript](https://arxiv.org/html/1708.05924v4), [DOI](https://doi.org/10.1287/msom.2020.0939). | Section 4.1.1 trains one RL stage while the other three stages use fixed base-stock policies; it tests the RL agent in each role and finds performance close to the all-base-stock benchmark in those settings. | The closest direct precedent for mixing fixed inventory rules and learned control at different echelons. Supports testing an upstream learner with fixed downstream behavior. | DQN, a serial Beer Game and base-stock co-players; not PPO with four separately tuned retailer (s,S) rules. It does not show that a hybrid always beats optimized heuristics. |
| Gijsbrechts, Boute, Van Mieghem and Zhang (2022), *Can Deep Reinforcement Learning Improve Inventory Management? Performance on Lost Sales, Dual-Sourcing, and Multi-Echelon Problems*, M&SOM 24(3), 1349–1368. [Institutional abstract](https://ciencia.ucp.pt/en/publications/can-deep-reinforcement-learning-improve-inventory-management-perf/), [DOI](https://doi.org/10.1287/msom.2021.1064). | The authors evaluate tuned A3C across three inventory problem classes, reporting performance competitive with strong heuristics and approximate dynamic programming, with substantial initial tuning effort. | Include a genuinely tuned heuristic comparator and budget for learning variability; an untuned parent alone is insufficient evidence of RL's value. | A3C rather than PPO; these claims were checked against the authors' institutional abstract. The linked full manuscript was inaccessible during this review. |
| Vanvuchelen, Gijsbrechts and Boute (2020), *Use of Proximal Policy Optimization for the Joint Replenishment Problem*, Computers in Industry 119, 103239. [Author manuscript](https://merit.url.edu/ws/portalfiles/portal/42792438/Use_of_Proximal_Policy_Optimization.pdf), [DOI](https://doi.org/10.1016/j.compind.2020.103239). | PPO learns replenishment behavior competitive with the studied heuristic alternatives. Table 1 uses a two-hidden-layer network, with 128 units per layer. | Supports PPO with a feed-forward MLP as a credible starting point for replenishment decisions. | Joint replenishment with its own transportation and demand assumptions, not the requested echelon split. Its hyperparameters are evidence of feasibility, not transferable optimal settings. |
| Kaynov, van Knippenberg, Menkovski, van Breemen and van Jaarsveld (2024), *Deep Reinforcement Learning for One-Warehouse Multi-Retailer inventory management*, IJPE 267, 109088. [Published paper](https://pure.tue.nl/ws/portalfiles/portal/317654690/1-s2.0-S0925527323003201-main.pdf), [DOI](https://doi.org/10.1016/j.ijpe.2023.109088). | Uses PPO and a factored multi-discrete action distribution to address growing allocation dimensions. Reports different outcomes across lost-sales and backordering settings; the proposed rationing mechanism matters. | Supports explicit action factorization, downstream state visibility and checking feasibility semantics. | Their learner controls allocation as well as replenishment. This experiment keeps native allocation and retailer request rules; adopting their rationing rule would change the simulator and is out of scope. |
| Schulman, Wolski, Dhariwal, Radford and Klimov (2017), *Proximal Policy Optimization Algorithms*. [Paper](https://arxiv.org/abs/1707.06347). | PPO alternates fresh rollout collection with multiple minibatch optimization epochs using a surrogate objective. | Use on-policy data, a declared clipped objective and likelihoods for the stochastic decisions that PPO actually controls. | General RL evidence, not an inventory benchmark or a guarantee of monotone improvement. |
| Agarwal, Schwarzer, Castro, Courville and Bellemare (2021), *Deep Reinforcement Learning at the Edge of the Statistical Precipice*, NeurIPS. [Paper](https://arxiv.org/abs/2108.13264). | Demonstrates how few training runs and point estimates can yield unreliable RL comparisons; motivates reporting uncertainty and training-run variability. | Use multiple independent PPO training seeds, freeze selection before confirmation, and distinguish trajectory uncertainty from training-seed variation. | General RL benchmarks, not evidence that any particular inventory architecture is superior. Four seeds improve visibility but still give limited precision about training variability. |

## Synthesis and design implications

**A hybrid is plausible; superiority is an empirical hypothesis.** The closest
precedent keeps other stages' policies fixed while learning one stage. Our
extension learns both DC replenishment decisions jointly while retaining four
retailer-specific, deterministic (s,S) rules. Freezing the retailer parameters
removes changes caused by simultaneous retailer learning. Retailer orders still
change with inventory and supply, so this does not make upstream demand
independent or remove network interactions. This is our design inference from
the problem structure and literature, not a reported theorem.

**Optimize the same network objective at both stages.** Retailer parameters must
be evaluated jointly using total network cost, rather than each retailer's local
cost. PPO's reward must include downstream lost-sales and holding costs, not
only costs booked at DCs. The unchanged native costs already express the
financial consequences of service; an added service floor or service reward
would contradict the user's clarified objective.

**Freezing has a real limitation.** Retailer parameters selected while upstream
uses the native policy are conditional on that supplier behavior. Better PPO
replenishment may change which retailer thresholds would be best. The requested
one-way procedure deliberately accepts this limitation. It is not joint
optimization or a bilevel optimum, and retailer retuning after PPO is outside
this experiment.

**Separate the source of improvement.** Compare the full hybrid to the same
frozen retailers with native upstream control, then to a cost-tuned upstream
(s,S) comparator with those exact retailers. This tests whether learning adds
value beyond retailer calibration and additional static upstream buffers.

**Use all available GPUs for independent work.** Parallel retailer parameter
vectors and PPO configurations/seeds provide evidence as well as throughput.
Sixteen GPUs do not imply sixteen learning agents or a need for a 16-GPU
synchronous learner. That execution choice is ours, informed by the existing
repository's single-GPU MLP-PPO implementation and the need to measure learning
variability.

## Repository evidence used in the plan

- [Parent baseline report](../src/s-s/README.md): current scenario and native
  evaluation semantics; historical CPU results are not paired GPU evidence.
- [Previous threshold-tuning report](../src/s-s-service-97/README.md): demonstrates
  the threshold override and reproducible CUDA comparisons. Its 97% constraint
  and globally shared multipliers do not define this new experiment.
- [Existing MLP-PPO report](../src/ppo/README.md): useful actor/critic, action
  likelihood and collector precedents. Its 545-day recipe, service gates and
  frozen-reference action restrictions must not be inherited without review.
- [Network](../configs/scenarios/retail_10n_2000sku_v1/graph/compiled_nodes.csv)
  and [supplier configuration](../configs/scenarios/retail_10n_2000sku_v1/supplier.yaml):
  four infinite-stock suppliers, two DCs and four retailers. Suppliers have no
  inbound replenishment actions. The hybrid therefore controls the two DCs'
  inbound replenishment with PPO.

All numerical search budgets, architecture widths and execution allocations in
the companion plan are proposed experiment settings, not prescriptions or
performance guarantees from the cited papers.
