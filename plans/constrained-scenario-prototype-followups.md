# Plan: constrained retail scenario research follow-ups

Keep one packaged `constrained_economic_sku_classes` scenario with 2,000 SKUs,
shared dispatch limits, a weekly capacity calendar, and three economic classes.
Use small scripts and focused checks for this research prototype.

## Give policies the decision context

The per-SKU MLP and GNN omit calendar phase, pool capacities and competing SKUs'
needs. Add cycle phase, known capacity schedules and a compact summary of stock
or replenishment needs per pool. Use the native graph/state and exclude future
realized demand or delays. Update feature checks for the new observations.

Compare native (s,S), a simple capacity/calendar-aware heuristic and a learned
policy under matched evaluation draws. Report cost components, service,
requested/accepted shipments and pool utilization by calendar phase and economic
class. Establish that these mechanisms affect useful decisions before large
training sweeps. Keep simulator transitions and feasibility in Inventory Lab.

## Choose evaluation protocols from evidence

Examples use 60 warmup days; generated protocols use 180. Compare startup and
later inventory, pipeline, costs and shortages to choose an appropriate warmup,
then consolidate smoke/development/final protocols. Keep selection/final seeds
separate and record batch grouping. Evaluate policies trained on the shorter
development horizon over the annual protocol before claiming continuing-operation
performance. Current recipe budgets are in the [examples guide](../examples/README.md#train-and-reload-a-policy).

## Reduce training overhead when needed

The imitation trainer recomputes train/validation metrics after loading the
selected state. Reuse that epoch's recorded metrics if this becomes an iteration
bottleneck. Avoid repeated storage of static features when experiments need
larger datasets. Start with the MLP and smoke recipes before expensive GNN runs.

## Simplify authoring without changing the runtime format

Keep direct packaging and optional economic variants, including useful uniform-
cost comparisons. Consider expressing variants as overrides or multipliers of
the packaged objective instead of restating class rates and regenerating the
default. Keep one authoring source for class rates.

Expanded YAML/CSV inputs are acceptable. YAML aliases or a small local authoring
script are low-priority options if repeated cost maps become difficult to edit.
Remove unused historical checkpoint readers and metadata fallbacks when useful;
retain current scenario-identity checks. Avoid a new configuration language,
runtime class registry or compatibility framework.

## Clarify business assumptions

Relate synthetic holding/shortage rates to product value and lost contribution.
Explain equal resource use per unit, independent stationary demand, infinite
supplier stock behind dispatch limits and per-SKU order charges as approximations.
Manufacturing and perishability are separate questions. Time-dependent demand
has its own [plan](time-dependent-demand.md). Production deployment and hardening
are outside this work.
