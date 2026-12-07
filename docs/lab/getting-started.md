# Get Started With Inventory Lab

Inventory Lab provides a multi-echelon, multi-SKU supply chain simulator,
Gymnasium-compatible environments, and Monte Carlo evaluation. Use it directly
to evaluate heuristics, train policies, or build your own discovery workflow.
Arena is optional for library users.

## Inventory Concepts

The task is to decide how much of each product to send to each location.
Sending too little can leave stores unable to meet customer demand; sending too
much ties up stock and incurs holding and transport costs. A **policy** is the
rule, learned model, or optimization program making those decisions. Inventory
Lab simulates the resulting shipments, sales, shortages, and costs.

| Term | Meaning in these examples |
| --- | --- |
| SKU (stock-keeping unit) | One distinct product or product variant tracked separately, such as a particular size of a particular item. The packaged scenario has 2,000 SKUs. |
| Echelon / multi-echelon | A stage / multiple stages of the supply chain. Here goods move from suppliers to distribution centers to stores. |
| Distribution center (DC) | A location that holds stock and replenishes stores. Customers buy at stores, not at the DCs in this scenario. |
| Node / lane | A location / a directed shipment route between two locations. |
| Replenishment | Sending more stock to a location. A policy requests quantities; the simulator determines what can actually ship. |
| Lead time / pipeline | The delay between dispatch and arrival / goods already shipped but still in transit. A forecast describes uncertainty; it does not reveal the next actual demand or delay. |
| On-hand inventory / inventory position | Stock physically at a location / that stock plus all inbound goods in transit in the native baseline policy. |
| Stockout / lost sales | A store cannot fulfill all demand for a product / the unfilled units are lost rather than saved as customer backorders. |
| Shared dispatch capacity | A limit on units shipped across a group of lanes and products in a day. Products compete for this allowance; it is not a storage-space limit. |
| Holding cost / lost-sale penalty | A charge for stock remaining on hand / a charge for customer demand that could not be filled. Their balance affects how much stock is worthwhile. |
| `(s, S)` policy | A reorder rule: when inventory position is at or below `s`, request enough to bring it toward `S`. The native baseline computes these levels from forecasts and costs and uses primary routes. |
| Episode / Monte Carlo evaluation | One simulated operating period / repeated episodes with sampled demand and shipment delays to estimate outcomes across possible futures. |
| Warmup / measurement | Initial days that evolve stock and goods in transit / the following days over which reported performance is measured. |

For example, a store with 8 units on hand and 12 inbound has an inventory
position of 20 units for that product. If its reorder point is 25 and its
order-up-to level is 40, an `(s, S)` rule requests 20 more units. Actual dispatch
can be smaller if its source has insufficient stock or shared capacity is
exhausted; delivery still takes time.

The packaged [`constrained_economic_sku_classes` scenario](../../inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md#the-problem-in-plain-language)
combines those physical limits with different holding and shortage costs for
different products. Its assumptions are synthetic, rather than calibrated to a
particular retailer. See [scenario inputs](scenarios.md) for the files defining
the network and economics, and [simulator mathematics](mathematics.md) for exact
transition and metric definitions.

## Requirements

Use Python 3.11–3.13 and Git for the library. The repository examples require
Python 3.13. A CPU runs the checked-in smoke and bounded training recipes; use
an NVIDIA GPU when increasing batches or training budgets. Examples use `uv`;
package consumers can install with `pip`.

## Install the Library

```bash
python -m pip install \
  "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Use `inventory-lab[torchrl]` for TorchRL integration. The packaged scenario bundle
is included in the library; the example scripts live in the repository.

## Run a Baseline From a Checkout

```bash
git clone https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git
cd retail-inventory-lab
cd examples
uv python install 3.13
uv sync --frozen
uv run --frozen python src/s-s/evaluate.py \
  --evaluation configs/evaluation/smoke.yaml \
  --output /tmp/inventory-lab-ss
```

This untuned `(s, S)` run evaluates `constrained_economic_sku_classes` through
the native simulator. The examples environment installs TorchRL and PyG for the
learning workflows; this heuristic does not use them. `smoke.yaml` runs two
episodes with seven warm-up and fourteen measured days. It checks execution and
artifact generation; it does not establish policy quality. Run example commands
from `examples/` so their relative paths resolve correctly. See the standalone
[imitation learning](../../examples/src/imitation/README.md) and
[PPO](../../examples/src/ppo/README.md) guides for training workflows, or the
[Arena walkthrough](../../examples/README.md) to explore recorded experiments
with your manager agent.

## Inspect the Results

The command prints metrics and writes `metrics.json`, `provenance.json`, and
`completion.json` under `/tmp/inventory-lab-ss/`. Native evaluation results
are saved below that directory. Open `summary.json` for aggregate results and
`episodes.parquet` for per-episode metrics.
See [evaluation](evaluation.md) before comparing candidate policies.
The examples guide explains [how to read the cost and service metrics](../../examples/README.md#read-the-results).

## Choose Your Next Step

- [Use the environment](environment.md) for a direct batched policy loop.
- [Implement a policy](policies.md) for a heuristic, model, or solver.
- [Train a policy](training.md) with imitation learning and PPO.
- [Create a scenario](scenarios.md) for a different network or operating conditions.

A scenario owns simulator truth. Runtime, policy, protocols, tracking, and output
paths remain separate caller inputs. The [library reference](reference.md)
describes those public contracts.
