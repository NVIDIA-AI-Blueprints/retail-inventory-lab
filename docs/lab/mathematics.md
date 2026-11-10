# Mathematical Appendix: Multi-Echelon Multi-SKU Inventory MDP and Policy POMDP

This appendix defines the Inventory Lab simulator's Markov decision process (MDP)
and policy-facing partially observable Markov decision process (POMDP) for an
arbitrary directed supply-chain graph. It covers multiple SKUs, per-edge
shipment actions, stochastic lead times, and explicit supply capacity
constraints. Each definition maps to a component of the inventory decision
problem. [A.10](#a10-single-sku-warehouse-and-retailer-example) works through a
single-SKU warehouse-and-retailer example using the same definitions.

---

## A.1 Network Graph and Index Sets

Define the supply-chain network as a directed graph $`\mathcal{G} = (\mathcal{N}, \mathcal{E})`$
over a set of SKUs $`\mathcal{K}`$.

The executable graph is defined only by the exact six compiled-graph CSV tables
inside a validated scenario bundle. No separate network configuration or YAML
topology schema participates in simulator construction.

**Nodes.** $`\mathcal{N}`$ is partitioned by role:

```math
\mathcal{N} = \mathcal{N}^{\text{sup}} \cup \mathcal{N}^{\text{wh}} \cup \mathcal{N}^{\text{ret}}
```

<details>
<summary>In plain English</summary>

```text
all locations = suppliers + intermediate storage locations + retailers
```

</details>

where $`\mathcal{N}^{\text{sup}}`$ are suppliers, $`\mathcal{N}^{\text{wh}}`$ are warehouses, and
$`\mathcal{N}^{\text{ret}}`$ are retailers (demand-bearing nodes). Let $`N = \vert \mathcal{N}\vert `$,
$`K = \vert \mathcal{K}\vert `$.

**Edges.** Each directed edge $`e \in \mathcal{E}`$ has:

- $`\text{src}(e), \text{dst}(e) \in \mathcal{N}`$: source and destination nodes
- $`\mathcal{A}_e \subseteq \mathcal{K}`$: the set of SKUs eligible to flow on $`e`$
  (from the compiled edge-SKU table)
- $`\underline{q}_{e}`$, $`\bar{q}_{e}`$: minimum and maximum per-shipment quantities

Let $`E = \vert \mathcal{E}\vert `$.

**Eligible action set.** Define the set of controllable (edge, SKU) pairs:

```math
\mathcal{F} = \{(e, k) : e \in \mathcal{E},\; k \in \mathcal{A}_e\}
```

<details>
<summary>In plain English</summary>

```text
allowed actions = all lane/product pairs permitted by the network
```

</details>

This is a strict subset of $`\mathcal{E} \times \mathcal{K}`$. For the internal baseline\_structure test fixture
network, $`\vert \mathcal{F}\vert  = 37`$ versus $`\vert \mathcal{E}\vert  \times \vert \mathcal{K}\vert  = 70`$.

**Derived sets.** For any node $`n`$:

```math
\mathcal{E}^{\text{in}}(n) = \{e \in \mathcal{E} : \text{dst}(e) = n\}, \qquad
\mathcal{E}^{\text{out}}(n) = \{e \in \mathcal{E} : \text{src}(e) = n\}
```

<details>
<summary>In plain English</summary>

```text
inbound lanes = lanes ending at this location
outbound lanes = lanes starting at this location
```

</details>

---

## A.2 State Variables

*MDP element: state variables.*

The hidden physical Markov state at the end of period $`t`$ is:

**Equation (S).**

```math
S_t = \bigl(\mathbf{I}_t,\; \mathbf{P}_t,\; t\bigr)
```

<details>
<summary>In plain English</summary>

```text
physical state = on-hand stock + in-transit shipments + current period
```

</details>

**On-hand inventory.** $`\mathbf{I}_t \in \mathbb{R}_{\geq 0}^{N \times K}`$, where $`I_{n,k,t}`$
is the on-hand stock of SKU $`k`$ at node $`n`$ after all period-$`t`$ events.

For one SKU, a warehouse has a scalar inventory $`I^w_t`$ and its $`R`$ retailers
have an inventory vector $`\mathbf{I}^r_t = (I^1_t, \ldots, I^R_t)`$. The
node-by-SKU matrix stores these quantities for every location and product;
see the [worked example](#a10-single-sku-warehouse-and-retailer-example).

**Pipeline inventory.** $`\mathbf{P}_t \in \mathbb{R}_{\geq 0}^{E \times K \times L_{\max}}`$,
where $`P_{e,k,t,\tau}`$ is the quantity of SKU $`k`$ in transit on edge $`e`$ due to arrive in
$`\tau`$ more periods, and $`L_{\max}`$ is the maximum realizable lead time across all edges.

With one SKU and fixed lead times, incoming stock can be stored in pipeline
vectors $`\mathbf{Q}^w_t`$ for the warehouse and $`\mathbf{Q}^r_t`$ for its
retailers. The tensor $`\mathbf{P}_t`$ indexes those quantities by edge, SKU, and
remaining time, supporting separate lanes and stochastic shipment delays.

The public `SimState.pipeline` tensor stores this logical remaining-time order
in dense storage. Transitions and full/partial resets retain its identity, so
in-place writes through a retained tensor or view affect subsequent arrivals.
Step 6 uses separate scratch for the overlapping shift: overwrite its prefix,
clear only the last bucket, insert shipments, and copy back. No circular cursor
or alternate physical order is exposed. This implementation leaves (T8) unchanged.

**Inventory position** (derived, not stored separately):

**Equation (IP).**

```math
\text{IP}_{n,k,t} = I_{n,k,t} + \sum_{e \in \mathcal{E}^{\text{in}}(n)}
\sum_{\tau=1}^{L_{\max}} P_{e,k,t,\tau}
```

<details>
<summary>In plain English</summary>

```text
inventory position = on-hand stock + sum of all incoming shipments
```

</details>

`SimState` also retains the most recent transition outputs and KPI accumulators
(for example, demand, lost sales, costs, cumulative cost, and cumulative
demand). These support observations and reporting but are not part of the
physical Markov state: they do not determine the next inventory or pipeline
state.

### Policy-facing observation

The flat policy interface is a partially observable Markov decision process
(POMDP). The pre-Step-1 observation used to choose $`\mathbf{a}_t`$ applies an
observation function to the end-of-period state and lost-sales output from
period $`t-1`$, plus the current decision snapshot $`X_t`$:

**Equation (OBS).**

```math
O_t = g(S_{t-1},\; \text{lost}_{t-1},\; X_t).
```

<details>
<summary>In plain English</summary>

```text
policy observation = visible summary of previous state + recent lost sales + current forecasts and costs
```

</details>

In addition to on-hand inventory, recent lost sales, time, and the features in
$`X_t`$, the function exposes only destination/SKU pipeline totals

**Equation (OBS-P).**

```math
\widehat{P}^{\mathrm{obs}}_{n,k,t} =
\sum_{e \in \mathcal{E}^{\text{in}}(n)}
\sum_{\tau=1}^{L_{\max}} P_{e,k,t-1,\tau}.
```

<details>
<summary>In plain English</summary>

```text
visible incoming stock = sum of shipments to this location for this product, across all lanes and arrival times
```

</details>

Thus the observation aggregates over both inbound edges and realized
remaining-time buckets. The edge identity and the bucket holding the next
arrival remain hidden: two physical states can have the same $`O_t`$ but
different arrivals in the next transition. Visible lead-time forecast moments
describe a distribution for decisions; they do not reveal sampled actual lead
times or future arrival buckets. This is the no-future-arrival-leak contract.

---

## A.3 Decision Variables (Action Space)

*MDP element: decision variables.*

At each period $`t`$, the controller chooses a shipment quantity for every eligible
(edge, SKU) pair:

**Equation (A).**

```math
\mathbf{a}_t = \{a_{e,k,t}\}_{(e,k) \in \mathcal{F}}, \qquad a_{e,k,t} \geq 0
```

<details>
<summary>In plain English</summary>

```text
action vector = one requested shipment quantity for every allowed lane/product pair
each requested quantity >= 0
```

</details>

where $`a_{e,k,t}`$ is the requested shipment of SKU $`k`$ along edge $`e`$.

With one inbound lane per location and one SKU, the action can be written as
$`(q^w_t, q^1_t, \ldots, q^R_t)`$: an order for the warehouse and each of its
$`R`$ retailers. Indexing actions by eligible (edge, SKU) pairs in
$`\mathcal{F}`$ supports multiple inbound lanes and products at a location.

---

## A.4 Exogenous Information

*MDP element: exogenous information.*

Two stochastic processes are realized each period.

**Demand.** For each demand node $`n \in \mathcal{N}^{\text{ret}}`$ and SKU $`k \in \mathcal{K}`$:

**Equation (D).**

```math
\tilde{D}_{n,k,t} \sim \text{Normal}\bigl(\mu^D_{n,k},\; \sigma^D_{n,k}\bigr), \qquad
D_{n,k,t} = \max\!\bigl(0,\; \lfloor \tilde{D}_{n,k,t} \rceil\bigr)
```

<details>
<summary>In plain English</summary>

```text
demand = max(0, round(Normal draw with configured demand mean and standard deviation))
```

</details>

where $`\lfloor \cdot \rceil`$ denotes rounding to the nearest integer. For
$`n \notin \mathcal{N}^{\text{ret}}`$, $`D_{n,k,t} = 0`$. Normal demand retains
this projection. The alternative `negative_binomial` family uses authored mean
$`\mu>0`$ and variance $`v=\sigma^2>\mu`$:

```math
r=\frac{\mu^2}{v-\mu},\qquad \theta=\frac{v-\mu}{\mu},\qquad
\Lambda\sim\mathrm{Gamma}(r,\text{scale}=\theta),\qquad
D\mid\Lambda\sim\mathrm{Poisson}(\Lambda).
```

<details>
<summary>In plain English</summary>

1. Start with the desired average demand and demand variance. Convert them
   into the Gamma distribution’s shape and scale using the formulas above.
2. Use that Gamma distribution to pick a random demand rate: the expected
   number of units for this particular draw.
3. Use a Poisson distribution with that rate to draw the actual demand as a
   whole number of units.

The first draw varies the demand rate; the second turns that rate into a
unit count.

</details>

Thus $`E[D]=\mu`$ and $`\mathrm{Var}(D)=\mu+\mu^2/r=v`$.
The integer counts need no clipping or projection. Draws are independent
across retailer/SKU pairs and periods; omitted pairs have zero demand.

**Lead times.** For each edge $`e`$ and SKU $`k \in \mathcal{A}_e`$, when an order is placed in
period $`t`$:

**Equation (L).**

```math
\tilde{L}_{e,k,t} \sim \text{Normal}\bigl(\mu^L_{e,k},\; \sigma^L_{e,k}\bigr), \qquad
L_{e,k,t} = \mathrm{clip}_{[L_{\min},L_{\max}]}
\!\left(\Pi(\tilde{L}_{e,k,t})\right)
```

<details>
<summary>In plain English</summary>

```text
lead time = clip(project(Normal transit-delay draw), minimum delay, maximum delay)
project = configured floor, round, or ceiling operation
```

</details>

where $`\Pi`$ is the configured floor, round, or ceiling projection. Stochastic
models author the inclusive integer support $`[L_{\min},L_{\max}]`$ explicitly;
projection occurs before clipping. The internal baseline test fixture authors $`[1,11]`$, with
$`11=\lceil 5 + 4(1.5)\rceil`$, and therefore uses 11 pipeline buckets rather
than the former mean-derived depth of 5. This is a model and state-shape change,
not a performance claim. The lead time is realized at order placement: once an
order enters the pipeline, its arrival time is deterministic. Lead-time parameters resolve
from lane-type defaults with optional per-edge overrides. Each edge's resolved moments are
replicated across its eligible SKUs; SKU-specific lead-time overrides are unsupported. As
with demand, a second actual-process family is available.

For `categorical` edge-day lead times, author probabilities $`p_{e,\ell}`$ over
positive integer days within support. A per-edge override replaces the complete
lane-group probability mapping. At setup, normalize accepted sum error (absolute
tolerance $`10^{-6}`$) and resolve float32 cumulative sampling thresholds. For
the resulting probabilities $`p_{e,\ell}`$, expose

```math
E[L_e]=\sum_\ell \ell p_{e,\ell},\qquad
\mathrm{Var}(L_e)=\sum_\ell (\ell-E[L_e])^2p_{e,\ell}.
```

<details>
<summary>In plain English</summary>

```text
average lead time = sum of (possible delay * probability of that delay)
lead-time variance = sum of ((possible delay - average lead time) squared * probability of that delay)
```

</details>

Each independent edge/day draw is shared across dispatched SKUs. The sampled
day enters the existing arrival bucket directly; there is no rounding or
clipping, and a one-day shipment arrives at Step 1 of the next transition.

For fixed lead times without an explicit upper clamp, resolve defaults and
overrides for actual edges, narrow means to float32, then define
$`L_{\max}=\max(L_{\min},\max_{e\in\mathcal E}\Pi(\mu^{L,32}_e))`$.
The same projection determines the fixed delay, including ties-to-even rounding.
Unused groups and overridden defaults do not contribute. Thus `1.49999999`
narrows to `1.5` and rounds to delay/depth 2. Explicit upper support and
stochastic sampling are unchanged. Corrected implicit depths also determine
the pipeline and its transition scratch shape.

---

## A.5 Transition Function

*MDP element: transition function.*

Given the state $`S_{t-1}`$ at the end of period $`t-1`$, the action $`\mathbf{a}_t`$, demand
realization $`\mathbf{D}_t`$, and lead-time realizations $`\mathbf{L}_t`$, the next state $`S_t`$
is produced by the following ordered steps. The numbering matches the canonical
simulator contract in this appendix.

---

**Step 1. Receive arrivals.** For each node $`n`$ and SKU $`k`$, pipeline orders with one
remaining period are delivered:

**Equation (T1).**

```math
R_{n,k,t} = \sum_{e \in \mathcal{E}^{\text{in}}(n)} P_{e,k,t-1,1}
```

<details>
<summary>In plain English</summary>

```text
arrivals = sum of incoming shipments with one period remaining
```

</details>

**Step 2. Realize available inventory.** Arrivals and (for supplier nodes) exogenous
production are added to on-hand:

**Equation (T2).**

```math
\tilde{I}_{n,k,t} =
\begin{cases}
I_{n,k,t-1} + R_{n,k,t} + Y_{n,k,t} & \text{if } n \in \mathcal{N}^{\text{sup}} \\
I_{n,k,t-1} + R_{n,k,t} & \text{otherwise}
\end{cases}
```

<details>
<summary>In plain English</summary>

```text
available stock = previous stock + arrivals + supplier production, where applicable
current supplier implementation = external source; outbound shipments do not deplete supplier stock
```

</details>

where $`Y_{n,k,t} \geq 0`$ is the exogenous production quantity at supplier $`n`$, subject to
supply capacity (see A.7).

> **Implementation note (current scope).** The simulator treats supplier nodes as
> external production sources rather than finite on-hand stock balances. Supplier
> inventory uses an initialization sentinel but never constrains or decreases with
> outbound shipments (`graph.supplier_mask` bypasses on-hand rationing and zeros the
> Step-5 deduction). In `uncapacitated` mode, outbound production has no supplier-level
> limit. In `capacitated` mode, a finite, strictly positive per-period capacity limits
> total realized outbound production without introducing supplier stock depletion.
> Finite supplier inventory, replenishment, and stock deduction are not supported.

**Step 3. Controller action.** The action passed to the transition was chosen
from the pre-Step-1 policy observation $`O_t`$ in equation (OBS). Although this
accounting sequence lists the action after arrivals, the policy does not
observe $`R_t`$, $`\tilde{\mathbf{I}}_t`$, or the realized pipeline bucket that
produces $`R_t`$. It chooses $`\mathbf{a}_t`$ per equation (A).

**Step 4. Constraint enforcement and proportional rationing.** The requested actions are
projected to feasible shipments $`\bar{\mathbf{a}}_t`$ in two stages.

*Stage 1: Proportional rationing.* For each source node $`n`$ and SKU $`k`$, compute total
outbound requests:

```math
O_{n,k,t} = \sum_{\substack{e \in \mathcal{E}^{\text{out}}(n) \\ k \in \mathcal{A}_e}}
a_{e,k,t}
```

<details>
<summary>In plain English</summary>

```text
total outbound requests = sum of requests for this product across outgoing lanes
```

</details>

If $`O_{n,k,t} > \tilde{I}_{n,k,t}`$, each request is scaled proportionally:

**Equation (T6a).**

```math
\bar{a}_{e,k,t}^{\text{(rat)}} =
\begin{cases}
a_{e,k,t} \cdot \dfrac{\tilde{I}_{n,k,t}}{O_{n,k,t}}
  & \text{if } O_{n,k,t} > \tilde{I}_{n,k,t},\; n = \text{src}(e) \\[6pt]
a_{e,k,t} & \text{otherwise}
\end{cases}
```

<details>
<summary>In plain English</summary>

```text
rationed shipment = requested shipment * (available stock / total outbound requests), when requests exceed stock
rationed shipment = requested shipment, otherwise
supplier sources = governed by their separate production-capacity rule
```

</details>

*Stage 2: Edge and capacity constraints.* After rationing, enforce per-edge shipment bounds
and capacity pool limits (see A.7) to produce the final realized shipment
$`\bar{a}_{e,k,t}`$. If the rationed quantity falls below the edge minimum, the shipment is
cancelled:

**Equation (T6b).**

```math
\bar{a}_{e,k,t} \in \{0\} \cup \bigl[\underline{q}_e,\; \bar{q}_e\bigr]
```

<details>
<summary>In plain English</summary>

```text
realized shipment = 0, or a quantity between the lane minimum and maximum
```

</details>

**Step 5. Deduct shipments from source inventory.** The post-shipment on-hand at each node
before demand is:

**Equation (T7).**

```math
I'_{n,k,t} = \tilde{I}_{n,k,t} - \sum_{\substack{e \in \mathcal{E}^{\text{out}}(n) \\
k \in \mathcal{A}_e}} \bar{a}_{e,k,t}
```

<details>
<summary>In plain English</summary>

```text
stock before customer demand = available stock - sum of realized outbound shipments
supplier stock deduction = bypassed in the current implementation
```

</details>

By construction of the rationing step, $`I'_{n,k,t} \geq 0`$.

**Step 6. Pipeline shift and new entries.** First, age all in-transit inventory by one
period. Then insert new shipments at the realized lead-time bucket:

**Equation (T8).**

```math
P_{e,k,t,\tau} =
\begin{cases}
P_{e,k,t-1,\tau+1} + \bar{a}_{e,k,t}
  & \text{if } \tau = L_{e,k,t} \text{ and } \bar{a}_{e,k,t} > 0 \\
P_{e,k,t-1,\tau+1}
  & \text{for } \tau = 1, \ldots, L_{\max} - 1,\; \tau \neq L_{e,k,t} \\
0
  & \text{if } \tau = L_{\max} \text{ and } L_{e,k,t} \neq L_{\max}
\end{cases}
```

<details>
<summary>In plain English</summary>

```text
new pipeline bucket = old bucket one period farther from arrival + new shipments due in this bucket
old bucket beyond maximum delay = 0
```

</details>

An order placed at period $`t`$ with realized lead time $`L_{e,k,t}`$ enters bucket
$`L_{e,k,t}`$. It shifts down by one each subsequent period and arrives (enters Step 1) at
period $`t + L_{e,k,t}`$.

**Step 7. Sample demand.** Draw $`D_{n,k,t}`$ from the selected family in A.4 for all
$`n \in \mathcal{N}^{\text{ret}},\; k \in \mathcal{K}`$.

**Step 8. Fulfillment and lost sales.** At each demand node, post-shipment inventory
satisfies demand up to what is on hand:

**Equation (T4a).**

```math
\text{sales}_{n,k,t} = \min\!\bigl(I'_{n,k,t},\; D_{n,k,t}\bigr)
```

<details>
<summary>In plain English</summary>

```text
sales = min(stock before customer demand, customer demand)
```

</details>

**Equation (T4b).**

```math
\text{lost}_{n,k,t} = D_{n,k,t} - \text{sales}_{n,k,t}
```

<details>
<summary>In plain English</summary>

```text
lost sales = customer demand - sales
```

</details>

**Equation (T4c).**

```math
I_{n,k,t} = I'_{n,k,t} - \text{sales}_{n,k,t}
```

<details>
<summary>In plain English</summary>

```text
end-of-period stock = stock before customer demand - sales
```

</details>

For non-demand nodes: $`I_{n,k,t} = I'_{n,k,t}`$.

For a single-SKU retailer $`i`$ with a fixed lead time $`L_r`$, the same balance
is $`I^i_t = [I^i_{t-1} + \bar{q}^i_{t-L_r} - d^i_t]^+`$, where
$`\bar{q}^i_{t-L_r}`$ is the realized shipment dispatched $`L_r`$ periods earlier,
$`d^i_t`$ is demand, and $`[x]^+ = \max(x, 0)`$. Equations (T4a)–(T4c) express
that balance for every node and SKU while tracking sales and lost sales
separately.

**Step 9. Compute costs.** See A.6.

**Step 10. Advance time.** Set $`t \leftarrow t + 1`$. A horizon-$`T`$ episode
executes exactly $`T`$ transitions and terminates when the post-transition time
reaches $`t \geq T`$.

---

## A.6 One-Period Cost and Reward

*MDP element: objective function.*

The one-period cost decomposes into five components:

**Equation (C).**

```math
c(S_t, \mathbf{a}_t) = c^{\text{hold}}_t + c^{\text{lost}}_t + c^{\text{fixed}}_t
+ c^{\text{var}}_t + c^{\text{ship}}_t
```

<details>
<summary>In plain English</summary>

```text
total cost = holding cost + lost-sales penalty + fixed ordering cost + variable ordering cost + shipping cost
```

</details>

**Holding cost** (charged on end-of-period on-hand):

```math
c^{\text{hold}}_t = \sum_{n \in \mathcal{N}} \sum_{k \in \mathcal{K}}
h_{n,k} \cdot I_{n,k,t}
```

<details>
<summary>In plain English</summary>

```text
holding cost = sum of (end-of-period stock * per-unit holding cost), across locations and products
```

</details>

**Lost-sales penalty:**

```math
c^{\text{lost}}_t = \sum_{n \in \mathcal{N}^{\text{ret}}} \sum_{k \in \mathcal{K}}
p_{n,k} \cdot \text{lost}_{n,k,t}
```

<details>
<summary>In plain English</summary>

```text
lost-sales penalty = sum of (unmet demand units * per-unit penalty), across retailers and products
```

</details>

**Fixed ordering cost** (charged per SKU activation on each edge):

```math
c^{\text{fixed}}_t = \sum_{(e,k) \in \mathcal{F}} K_e \cdot
\mathbb{1}\!\left[\bar{a}_{e,k,t} > 0\right]
```

<details>
<summary>In plain English</summary>

```text
fixed ordering cost = sum of the lane fee for every lane/product pair with a positive realized shipment
```

</details>

**Variable ordering cost:**

```math
c^{\text{var}}_t = \sum_{(e,k) \in \mathcal{F}} c^v_{e,k} \cdot \bar{a}_{e,k,t}
```

<details>
<summary>In plain English</summary>

```text
variable ordering cost = sum of (realized shipment quantity * per-unit ordering cost)
```

</details>

**Shipping cost:**

```math
c^{\text{ship}}_t = \sum_{(e,k) \in \mathcal{F}} c^s_{e,k} \cdot \bar{a}_{e,k,t}
```

<details>
<summary>In plain English</summary>

```text
shipping cost = sum of (realized shipment quantity * per-unit shipping cost)
```

</details>

Scalar reward is $`r_t = -c(S_t, \mathbf{a}_t)`$. Cost decomposition is always preserved
alongside the scalar.

Every coefficient charged in these five terms is resolved from the immutable
scenario's actual `CostModule` parameters. Cost values in the policy-visible
snapshot $`X_t`$ may change a decision, but they never replace the scenario
parameters used to compute costs, rewards, or KPIs.

---

## A.7 Constraints

**Supply capacity.** Total outbound flow from each supplier is bounded per period:

**Equation (X1).**

```math
\sum_{\substack{e \in \mathcal{E}^{\text{out}}(n) \\ k \in \mathcal{A}_e}}
\bar{a}_{e,k,t} \leq C^{\text{sup}}_{n,t} \qquad \forall\, n \in \mathcal{N}^{\text{sup}}
```

<details>
<summary>In plain English</summary>

```text
sum of all realized outbound supplier shipments <= supplier production capacity for this period
```

</details>

The uncapacitated supplier is the special case $`C^{\text{sup}}_{n,t} = \infty`$.
In capacitated mode, $`C^{\text{sup}}_{n,t}`$ remains finite and strictly positive
in the simulator's float32 execution dtype and acts as an outbound-production
limit. In both modes, the supplier remains an external source: the bound does
not represent an on-hand stock balance, and realized outbound shipments do not
deplete supplier inventory.

**Edge shipment bounds.** Each shipment is either zero or within the per-edge band:

**Equation (X2).**

```math
\bar{a}_{e,k,t} \in \{0\} \cup [\underline{q}_e,\; \bar{q}_e]
\qquad \forall\, (e,k) \in \mathcal{F}
```

<details>
<summary>In plain English</summary>

```text
each realized shipment = 0, or a quantity within the lane shipment limits
```

</details>

**Shared capacity pools.** For each capacity pool $`p`$ with member edge set $`\mathcal{M}_p`$,
consumption coefficient $`\alpha^p_e`$, and time-bucketed capacity $`C^p_t`$:

**Equation (X3).**

```math
\sum_{e \in \mathcal{M}_p} \alpha^p_e \sum_{k \in \mathcal{A}_e}
\bar{a}_{e,k,t} \leq C^p_t
```

<details>
<summary>In plain English</summary>

```text
shared capacity used = sum of (lane consumption coefficient * sum of product shipments on that lane)
shared capacity used <= pool capacity for this period
```

</details>

**Inventory nonnegativity** (guaranteed by rationing):

**Equation (X4).**

```math
I_{n,k,t} \geq 0 \qquad \forall\, n, k
```

<details>
<summary>In plain English</summary>

```text
end-of-period stock >= 0, for every location and product
```

</details>

---

## A.8 Objective

The optimal policy minimizes expected discounted cost:

**Equation (O).**

```math
\pi^{\star} \in \arg\min_{\pi} \;
\mathbb{E}_{\pi}\!\left[\sum_{t=1}^{T} \gamma^{t-1}\, c(S_t, \mathbf{a}_t)\right]
```

<details>
<summary>In plain English</summary>

```text
best policy = policy with the lowest expected sum of discounted period costs
weight of a period = discount factor raised to (period - 1)
```

</details>

or equivalently maximizes discounted reward $`r_t = -c(S_t, \mathbf{a}_t)`$. The Bellman
equation is:

```math
V^{\star}(s) = \min_{\mathbf{a} \in \mathcal{A}(s)}
\Bigl\{ c(s, \mathbf{a}) + \gamma\, \mathbb{E}\bigl[V^{\star}(S_{t+1})
\mid S_t = s,\, \mathbf{a}_t = \mathbf{a}\bigr] \Bigr\}
```

<details>
<summary>In plain English</summary>

```text
best future cost from this state = min over feasible actions of (immediate cost + discount factor * expected best cost from next state)
```

</details>

### Empirical tail risk

For equally weighted episode costs $`x_1,\ldots,x_B`$, sorted in ascending
order, the nearest-rank empirical VaR is $`v=x_{(\lceil\alpha B\rceil)}`$.
For $`0<\alpha<1`$, expected shortfall (CVaR) is

```math
\mathrm{CVaR}_\alpha
= v + \frac{1}{B(1-\alpha)}\sum_{i=1}^{B}\max(x_i-v,0).
```

<details>
<summary>In plain English</summary>

```text
CVaR = VaR threshold + sum of costs above that threshold / (number of episodes * tail probability)
tail probability = 1 - confidence level
cost above threshold = max(episode cost - VaR threshold, 0)
```

</details>

This averages exactly the upper $`1-\alpha`$ probability mass, taking only
the required fraction of the boundary atom. It is generally different from
the conditional mean of every sample greater than or equal to VaR in a
discrete distribution, including when samples tie at VaR.

At $`\alpha=0.95`$, 19 zeros and one cost of 1,000 yield CVaR 1,000;
costs 0–19 yield 19; costs 0–99 yield 97. For costs 0–29, the upper
1.5 samples give $`(29+0.5\cdot28)/1.5=86/3`$. A constant distribution,
including a single sample, has VaR and CVaR equal to that constant.
Simulator batch KPIs and evaluation summaries use the same simulator-owned
calculation. Evaluation weights all episode records equally, rather than
averaging batch CVaRs. Historical `cvar_95` values from the former inclusive
tail slice can differ; saved artifacts are not rewritten. The nearest-rank
VaR convention and ordinary summary quantiles are unchanged.

### Evaluation stockout semantics

Over the measured window, a stockout event is one retailer/SKU/period cell
with positive lost sales. The persisted descriptive count and its supported
evaluation alias are identical:

```math
\text{stockout\_events}
= \text{stockout\_node\_sku\_days}
= \sum_{t \in \mathcal{T}_{\mathrm{measured}}}
  \sum_{n \in \mathcal{N}^{\mathrm{ret}}}
  \sum_{k \in \mathcal{K}}
  \mathbb{1}\!\left[\text{lost}_{n,k,t} > 0\right].
```

<details>
<summary>In plain English</summary>

```text
stockout events = count of retailer/product/period cells with any lost sales, during the measurement window
```

</details>

Service level remains a normalized metric with different units:

```math
\text{service\_level}
= 1 - \frac{\text{stockout\_events}}
{T_{\mathrm{measured}}\,|\mathcal{N}^{\mathrm{ret}}|\,|\mathcal{K}|}.
```

<details>
<summary>In plain English</summary>

```text
service level = 1 - stockout events / (measured periods * number of retailers * number of products)
```

</details>

The denominator contains every compiled retailer/SKU cell in every measured
period, including cells with no positive demand or lost sales. Consequently,
service level is bounded in $`[0,1]`$ and is not itself a stockout count.

---

## A.9 Tensor Shapes for Batched GPU Implementation

For $`B`$ parallel environments:

| Tensor | Shape | Description |
|---|---|---|
| $`\mathbf{I}_t`$ | $`(B,\, N,\, K)`$ | On-hand inventory |
| $`\mathbf{P}_t`$ | $`(B,\, E,\, K,\, L_{\max})`$ | Hidden pipeline inventory by realized arrival bucket |
| $`\mathbf{D}_t`$ | $`(B,\, \vert \mathcal{N}^{\text{ret}}\vert ,\, K)`$ | Demand realizations |
| $`\mathbf{a}_t`$ | $`(B,\, \vert \mathcal{F}\vert )`$ | Requested actions (eligible subset) |
| $`\bar{\mathbf{a}}_t`$ | $`(B,\, \vert \mathcal{F}\vert )`$ | Post-rationing realized shipments |
| $`\mathbf{R}_t`$ | $`(B,\, N,\, K)`$ | Arrivals |
| $`\mathbf{c}_t`$ | $`(B,\, 5)`$ | Decomposed cost components |
| $`r_t`$ | $`(B,)`$ | Scalar reward |
| $`\text{lost}_t`$ | $`(B,\, \vert \mathcal{N}^{\text{ret}}\vert ,\, K)`$ | Lost-sales quantities |

A static index map $`\phi : \{1, \ldots, \vert \mathcal{F}\vert \} \to \mathcal{E} \times \mathcal{K}`$
maps each position in the flat action vector to its (edge, SKU) pair. This map is computed
once at graph compilation time.

For the internal baseline\_structure test fixture network ($`N=5, E=7, K=10, \vert \mathcal{F}\vert =37`$) with $`B=4096`$ and
$`L_{\max}`$ determined by the lead-time distribution support, the total state tensor footprint
per environment is $`5 \times 10 + 7 \times 10 \times L_{\max}`$ floats.

---

## A.10 Single-SKU Warehouse-and-Retailer Example

Consider an external supplier feeding one warehouse $`w`$, which serves $`R`$
retailers indexed by $`i=1,\ldots,R`$. There is one SKU and one inbound lane
per location. Supplier-to-warehouse shipments take a fixed $`L_w \geq 1`$
periods; warehouse-to-retailer shipments take a fixed $`L_r \geq 1`$ periods.
The warehouse has no customer demand, and retailers have no outbound lanes.

Let $`q^w_t`$ and $`q^i_t`$ denote requested shipments to the warehouse and
retailer $`i`$. Their realized quantities after rationing and capacity checks
are $`\bar{q}^w_t`$ and $`\bar{q}^i_t`$. A shipment dispatched in period $`t`$
arrives in period $`t+L_w`$ or $`t+L_r`$, respectively. Requests at period $`t`$
use the pre-arrival policy observation described in A.2.

On-hand stock is $`I^w_t`$ at the warehouse and
$`\mathbf{I}^r_t=(I^1_t,\ldots,I^R_t)`$ at retailers. At the end of period
$`t`$, fixed-delay pipeline vectors list shipments in order of their next
arrival:

```math
\mathbf{Q}^w_t = (\bar{q}^w_{t-L_w+1},\ldots,\bar{q}^w_t),\qquad
\mathbf{Q}^i_t = (\bar{q}^i_{t-L_r+1},\ldots,\bar{q}^i_t),\qquad
\mathbf{Q}^r_t = (\mathbf{Q}^1_t,\ldots,\mathbf{Q}^R_t).
```

<details>
<summary>In plain English</summary>

```text
warehouse pipeline = shipments to the warehouse, ordered from next arrival to latest arrival
retailer pipelines = the same arrival-ordered list for each retailer
```

</details>

The first entry arrives next period. Pre-episode entries encode the initial
pipeline, or are zero when the pipeline starts empty. Retailer demand is
$`d^i_t`$, and $`[x]^+=\max(x,0)`$.

| Model component | Single-SKU example | Graph formulation |
|---|---|---|
| State | $`S_t=(I^w_t,\mathbf{Q}^w_t,\mathbf{I}^r_t,\mathbf{Q}^r_t,t)`$ | (S): on-hand scalars and vectors become an $`N\times K`$ matrix; pipelines become an $`E\times K\times L_{\max}`$ tensor with realized arrival buckets. |
| Requested actions | $`\mathbf{a}_t=(q^w_t,q^1_t,\ldots,q^R_t)`$ | (A): each eligible (edge, SKU) pair has a separate shipment request. |
| Retailer balance | $`I^i_t=[I^i_{t-1}+\bar{q}^i_{t-L_r}-d^i_t]^+`$ | (T1), (T4a)–(T4c), (T7): arrivals, sales, lost sales, and remaining inventory are accounted for separately for every node and SKU. |
| Warehouse balance | $`I^w_t=I^w_{t-1}+\bar{q}^w_{t-L_w}-\sum_{i=1}^R\bar{q}^i_t`$ | (T2), (T6a), (T7): every storage node receives arrivals and deducts realized outbound shipments; proportional rationing keeps deductions within available stock. |
| Holding cost | $`c^{\mathrm{hold}}_t=h^w I^w_t+h^r\sum_{i=1}^R I^i_t`$ for warehouse holding rate $`h^w`$ and a shared retailer rate $`h^r`$ | (C): holding rates can differ by node and SKU; total cost also includes lost-sales penalties, fixed ordering, variable ordering, and shipping. |

For example, a retailer with 4 units on hand, 3 arriving units, and demand of
10 sells 7 units, loses 3 sales, and ends with zero inventory. The positive-part
balance gives $`[4+3-10]^+=0`$; (T4a)–(T4c) also retain the sales and lost-sales
quantities needed for costs and KPIs.

The same accounting applies to multiple warehouses, multiple SKUs, and
stochastic lead times by using the graph indices and pipeline buckets in
A.1–A.7. In this example $`R`$ counts retailers; $`K`$ continues to count SKUs
and equals one.

---

## A.11 Extensibility Notes

The formulation is parameterized so that the following changes require only substituting the
relevant module, not restructuring the state or transition:

- **Demand distribution.** Replace $`F^D_{n,k}`$ in A.4. Normal draws use the
  projection $`\max(0, \lfloor \cdot \rceil)`$; negative-binomial counts are
  already nonnegative integers.
- **Lead-time distribution.** Replace $`F^L_{e,k}`$ in equation (L). The bucket-based pipeline
  representation in (T8) is invariant to the distribution family.
- **Rationing rule.** Replace proportional scaling in (T6a) with priority-based sequential
  allocation using the `priority_rank` attribute on edges, or any other allocation rule. The
  interface is: given requests $`\{a_{e,k,t}\}`$ and available stock $`\tilde{I}_{n,k,t}`$, produce
  feasible shipments $`\{\bar{a}_{e,k,t}\}`$ satisfying
  $`\sum_e \bar{a}_{e,k,t} \leq \tilde{I}_{n,k,t}`$.
- **Backorders.** Replace (T4b) with a backlog accumulator and modify (T4c) to allow negative
  inventory position. Requires adding backorder state $`B_{n,k,t}`$ to $`S_t`$.
- **Supply model.** The exogenous production term $`Y_{n,k,t}`$ in (T2) can be replaced with
  any supply process (stochastic yield, scheduled production, etc.) subject to constraint (X1).

---

## A.12 Dynamic Policy-Input Snapshot and Baseline SS Policy

Before each action, the simulator publishes one atomic policy-visible snapshot:

```math
X_t = \left(
  \mu^D_t,\sigma^D_t,\mu^L_t,\sigma^L_t,
  h_t,p_t,K_t,c^v_t,c^s_t
\right).
```

<details>
<summary>In plain English</summary>

```text
decision snapshot = demand means and standard deviations + lead-time means and standard deviations + holding, lost-sales, fixed-order, variable-order, and shipping cost forecasts
```

</details>

For a batch of $`B`$ synchronized environments, demand moments have shape
$`(B,N_{\mathrm{ret}},K)`$ and lead-time moments have shape $`(B,E)`$. Costs are
shared across batch rows: holding has shape $`(N,K)`$, lost-sales penalty
$`(N_{\mathrm{ret}},K)`$, fixed order $`(E)`$, and variable order and shipping
$`(E,K)`$. Configured values are finite, nonnegative `float32` tensors on the
simulator device by construction; lead-time means are strictly positive, and a
zero demand mean has zero demand standard deviation. The resolver publishes
these already-validated scenario-module outputs as a trusted configured
snapshot without repeating numeric guards or extracting device scalars on
every decision. An external provider crosses a separate trust boundary: its
complete candidate is checked for type, shape, dtype, device, finiteness, sign,
and the zero-demand rule before publication.

For Normal families these forecasts retain their pre-projection parameters.
Negative-binomial demand and categorical lead times expose their actual
mean and standard deviation to float32 precision, derived from the same
parameters used for sampling. These are distribution moments, never future
draws. Demand moments are stationary per-period rates; lead-time demand uses them for every period spanned
by the current lead-time forecast. The resolver owns an internal
configured-versus-external origin marker. The marker is not part of
`PolicyInputs`, observations, serialization, or scientific metadata, and a
provider cannot select the configured trusted path. For a contract-compliant
provider that does not mutate simulator state, a resolution or validation
failure leaves the prior snapshot unchanged. No rollback is promised for
arbitrary mutation performed inside trusted-local provider code. Policy-visible
cost forecasts influence decisions only; the scenario cost module remains the
source of all five costs charged by transition $`t`$.

VecEnv and TorchRL append the snapshot to the existing flat observation in
fixed row-major order:

1. demand mean;
2. demand standard deviation;
3. lead-time mean;
4. lead-time standard deviation;
5. holding;
6. lost-sales penalty;
7. fixed order;
8. variable order; and
9. shipping.

Shared costs are expanded across batch rows only while constructing the
observation. Terminal diagnostics retain the just-charged snapshot; an
autoreset observation receives a newly resolved step-zero snapshot.

### Baseline SS reorder calculation

The maintained heuristic config is exactly:

```yaml
kind: baseline_ss_policy
```

`build_policy(config, graph)` constructs `BaselineSSPolicy` from graph topology
only. Maintained experiments provide explicit initial inventory; unspecified
non-supplier node/SKU entries start at zero.

For each node/SKU, the primary inbound edge is the eligible edge with lowest
priority rank, breaking ties by edge tensor index. Only primary lines with
reachable downstream retailer demand are active. Along that primary-supply
tree, means add and variances add under the POC assumption that retailer demand
streams are independent. The effective penalty is the maximum current
lost-sales penalty among reachable downstream retailer/SKU streams.

For an active line with rolled demand moments $`(\mu_d,\sigma_d)`$, primary-edge
lead-time moments $`(\mu_l,\sigma_l)`$, fixed cost $`K`$, destination holding cost
$`h`$, and effective penalty $`p`$:

```math
q_0 = \sqrt{\frac{2K\mu_d}{h}},
\qquad
\alpha_{\mathrm{raw}} =
\frac{p\mu_d}{p\mu_d+hq_0},
```

<details>
<summary>In plain English</summary>

```text
initial order size = square root of (2 * fixed ordering fee * mean demand / holding cost)
raw target probability = penalty * mean demand / (penalty * mean demand + holding cost * initial order size)
```

</details>

```math
\alpha =
\mathrm{clamp}\!\left(
  \alpha_{\mathrm{raw}},
  \mathrm{tiny}_{32},
  1-\epsilon_{32}
\right),
\qquad Q=\lceil q_0\rceil,
```

<details>
<summary>In plain English</summary>

```text
usable target probability = clamp(raw target probability, smallest positive normal float32 value, 1 - float32 machine precision)
order quantity = round initial order size up to a whole unit
```

</details>

```math
\mu_{\mathrm{LD}}=\mu_d\mu_l,
\qquad
\mathrm{variance}_{\mathrm{LD,proxy}}=
\mu_l\sigma_d^2,
\qquad
\sigma_{\mathrm{LD,proxy}}=\sigma_d\sqrt{\mu_l},
```

<details>
<summary>In plain English</summary>

```text
mean demand during transit = mean demand per period * mean transit time
proxy variance during transit = mean transit time * demand variance per period
proxy standard deviation during transit = demand standard deviation * square root of mean transit time
transit-time variability = omitted by this heuristic proxy
```

</details>

```math
s=\left\lceil
\mu_{\mathrm{LD}}+\Phi^{-1}(\alpha)\sigma_{\mathrm{LD,proxy}}
\right\rceil,
\qquad S=s+Q.
```

<details>
<summary>In plain English</summary>

```text
reorder threshold = round up (mean demand during transit + Normal quantile at target probability * proxy standard deviation during transit)
stock target = reorder threshold + order quantity
```

</details>

The lead-time-demand variance above is deliberately a
constant-mean-lead-time heuristic proxy, not the general variance of demand
accumulated over a stochastic lead time. In particular, it omits a term
proportional to $`\sigma_l^2`$. Lead-time forecast standard deviation $`\sigma_l`$
remains observable in $`X_t`$ but is intentionally unused by this heuristic;
changing only $`\sigma_l`$ does not change $`q_0`$, $`\alpha`$, $`Q`$, $`s`$, $`S`$, or the
resulting action. This policy approximation is separate from the simulator's
actual stochastic lead-time sampler, which continues to use the scenario's
configured actual lead-time standard deviation when realizing pipeline delays.

Inventory position is on-hand plus every inbound pipeline bucket. The policy
requests $`\max(S-\mathrm{IP},0)`$ when $`\mathrm{IP}\leq s`$, and zero otherwise.
Only the primary action slot is populated; simulator feasibility and rationing
remain authoritative. For $`\mu_d=0`$, the contract requires
$`\sigma_d=Q=s=S=0`$ and no request. Positive-demand active rows require strictly
positive $`K`$, $`h`$, and $`p`$. Variable-order and shipping costs are observed and
charged but do not change this EOQ calculation.

### Matched-treatment reproducibility

Every rollout uses the named `demand` and `actual_lead_time` random streams
unconditionally. Matched treatments therefore require identical episode and
named-stream provenance. Forecast and cost trajectories are not persisted.
