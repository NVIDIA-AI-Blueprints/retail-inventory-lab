"""Allocate discrete DP order pairs with source feasibility and pool prices.

The packed scenario has two primary stores per DC/SKU. Enumerating their
action pairs enforces source stock jointly. A pool shadow-price search then
chooses complete order batches under current daily dispatch capacity. Native
rationing still validates the returned requests in the caller and simulator.
"""

import torch
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim import proportional_rationing
from torch import Tensor


class PairAllocator:
    """Coordinate at most two primary retailers per source/SKU resource."""

    def __init__(
        self,
        graph: CompiledGraph,
        nodes: Tensor,
        skus: Tensor,
        primary_actions: Tensor,
        alternate_actions: Tensor,
        iterations: int = 22,
    ) -> None:
        """Build static source/SKU pairs and their graph-owned capacity pools."""
        self.graph = graph
        self.nodes = nodes
        self.skus = skus
        self.primary_actions = primary_actions
        self.alternate_actions = alternate_actions
        self.iterations = iterations
        self.items = nodes.numel()
        edge = graph.action_edge[primary_actions]
        source = graph.edge_src[edge]
        labels = (source * graph.num_skus + skus).cpu().tolist()
        primary_pools = graph.capacity_pools.edge_pool_idx[edge].cpu().tolist()
        primary_coefficients = graph.capacity_pools.pool_edge_coeff[edge].cpu().tolist()
        grouped: dict[int, list[int]] = {}
        for item, label in enumerate(labels):
            grouped.setdefault(label, []).append(item)
        pairs = []
        source_nodes = []
        source_skus = []
        pool_indices = []
        coefficients = []
        for label, members in sorted(grouped.items()):
            if len(members) > 2:
                raise ValueError(
                    "Pair allocation supports at most two primary stores per DC/SKU"
                )
            padded = members + [self.items] * (2 - len(members))
            first_pool = primary_pools[members[0]]
            if first_pool < 0 or any(
                primary_pools[item] != first_pool for item in members
            ):
                raise ValueError(
                    "Each source/SKU pair must share one declared dispatch pool"
                )
            pairs.append(padded)
            source_nodes.append(label // graph.num_skus)
            source_skus.append(label % graph.num_skus)
            pool_indices.append(first_pool)
            coefficients.append(
                [
                    primary_coefficients[item] if item < self.items else 0.0
                    for item in padded
                ]
            )
        device = graph.device
        self.pairs = torch.tensor(pairs, device=device, dtype=torch.long)
        self.source_nodes = torch.tensor(source_nodes, device=device, dtype=torch.long)
        self.source_skus = torch.tensor(source_skus, device=device, dtype=torch.long)
        self.pool_index = torch.tensor(pool_indices, device=device, dtype=torch.long)
        self.coefficients = torch.tensor(coefficients, device=device)
        self.pools = graph.capacity_pools.pool_daily_cap.numel()
        self.action_pool = graph.capacity_pools.edge_pool_idx[graph.action_edge]
        self.action_coefficients = graph.capacity_pools.pool_edge_coeff[
            graph.action_edge
        ]
        self.action_sources = graph.edge_src[graph.action_edge]
        boundaries = graph.capacity_pools.bucket_day_boundaries.cpu()
        cycle = graph.capacity_pools.cycle_length
        self.calendar = (
            (
                torch.searchsorted(boundaries, torch.arange(cycle), right=True) - 1
            ).tolist()
            if cycle
            else []
        )
        self.has_groups = torch.zeros(self.pools, dtype=torch.bool, device=device)
        self.has_groups[self.pool_index] = True
        self.groups_by_pool = [
            (pool, torch.where(self.pool_index == pool)[0])
            for pool in sorted(set(pool_indices))
        ]
        self.statistics = torch.zeros(4, device=device, dtype=torch.float64)

    def _pool_usage(self, quantity: Tensor) -> Tensor:
        """Sum resource use from one selected option per source/SKU pair."""
        result = torch.zeros(quantity.shape[0], self.pools, device=quantity.device)
        result.scatter_add_(1, self.pool_index[None].expand_as(quantity), quantity)
        return result

    @torch.no_grad()
    def __call__(
        self,
        parent_requests: Tensor,
        valid: Tensor,
        quantities: Tensor,
        advantages: Tensor,
        source_offer: Tensor,
        day: int,
    ) -> Tensor:
        """Return whole primary orders while reserving all unsupported parent flows.

        ``quantities`` and ``advantages`` have shape (batch, retail items,
        choices). Quantities are physical SKU units, and advantage is estimated
        model cost relative to action zero in currency units. Choice zero must
        have zero quantity and zero advantage. The returned tensor has the same
        shape as the parent's flat requests. No real state tensor is mutated.
        """
        graph = self.graph
        batch, items, choices = quantities.shape
        if (
            items != self.items
            or advantages.shape != quantities.shape
            or valid.shape != quantities.shape[:2]
        ):
            raise ValueError(
                "DP pair inputs must preserve batch, retail-item and choice axes"
            )
        offered = source_offer.clamp_min(0)
        time_step = torch.full((batch,), day, device=graph.device, dtype=torch.long)
        fallback = parent_requests.clone()
        fallback[:, self.primary_actions] = torch.where(
            valid, 0.0, fallback[:, self.primary_actions]
        )
        fallback[:, self.alternate_actions] = torch.where(
            valid, 0.0, fallback[:, self.alternate_actions]
        )
        fallback = proportional_rationing(
            fallback, offered, graph, time_step=time_step
        )[:, graph.action_edge, graph.action_sku].clamp_min(0)
        source_use = torch.zeros(
            batch, graph.num_nodes * graph.num_skus, device=graph.device
        )
        source_labels = self.action_sources * graph.num_skus + graph.action_sku
        source_use.scatter_add_(1, source_labels[None].expand_as(fallback), fallback)
        free_stock = (
            offered[:, self.source_nodes, self.source_skus]
            - source_use[:, self.source_nodes * graph.num_skus + self.source_skus]
        ).clamp_min(0)
        reserved = torch.zeros(batch, self.pools, device=graph.device)
        pooled = self.action_pool >= 0
        reserved.scatter_add_(
            1,
            self.action_pool[pooled][None].expand(batch, -1),
            fallback[:, pooled] * self.action_coefficients[pooled],
        )
        pools = graph.capacity_pools
        if self.calendar:
            current_capacity = pools.pool_bucket_daily_caps[
                :, self.calendar[day % pools.cycle_length]
            ]
        else:
            current_capacity = pools.pool_daily_cap
        available_capacity = (current_capacity[None] - reserved).clamp_min(0)
        dummy_cost = torch.full((batch, 1, choices), float("inf"), device=graph.device)
        dummy_cost[..., 0] = 0.0
        dummy_quantity = torch.zeros(batch, 1, choices, device=graph.device)
        item_cost = torch.where(valid[..., None], advantages, dummy_cost)
        item_quantity = torch.where(valid[..., None], quantities, 0.0)
        item_cost = torch.cat([item_cost, dummy_cost], 1)
        item_quantity = torch.cat([item_quantity, dummy_quantity], 1)
        first_quantity = item_quantity[:, self.pairs[:, 0]]
        second_quantity = item_quantity[:, self.pairs[:, 1]]
        total_quantity = first_quantity[..., :, None] + second_quantity[..., None, :]
        pool_quantity = (
            first_quantity[..., :, None] * self.coefficients[None, :, :1, None]
            + second_quantity[..., None, :] * self.coefficients[None, :, 1:, None]
        )
        pair_cost = (
            item_cost[:, self.pairs[:, 0], :, None]
            + item_cost[:, self.pairs[:, 1], None, :]
        )
        pair_cost = pair_cost.masked_fill(
            total_quantity > free_stock[..., None, None] + 1e-5, float("inf")
        )
        pair_cost = pair_cost.flatten(-2)
        pool_quantity = pool_quantity.flatten(-2)
        del total_quantity

        def select(price: Tensor) -> tuple[Tensor, Tensor]:
            """Select a complete pair under current per-pool shadow prices."""
            objective = pair_cost + price[:, self.pool_index, None] * pool_quantity
            index = objective.argmin(-1)
            selected_units = pool_quantity.gather(-1, index[..., None]).squeeze(-1)
            return index, self._pool_usage(selected_units)

        zero = torch.zeros(batch, self.pools, device=graph.device)
        unconstrained, initial_usage = select(zero)
        binding = initial_usage > available_capacity + 1e-4
        maximum_gain = ((-pair_cost).clamp_min(0) / pool_quantity.clamp_min(1e-6)).amax(
            (1, 2)
        )
        lower = zero.clone()
        upper = (maximum_gain[:, None] + 1).expand(-1, self.pools).clone()
        for _ in range(self.iterations):
            middle = (lower + upper) * 0.5
            _, usage = select(middle)
            excess = usage > available_capacity
            lower = torch.where(excess, middle, lower)
            upper = torch.where(excess, upper, middle)
        shadow = torch.where(binding, upper, 0.0)
        selected, allocated_usage = select(shadow)
        selected = torch.where(binding[:, self.pool_index], selected, unconstrained)
        # Identical item breakpoints can make the dual jump over capacity.
        # Upgrade complete pairs from the feasible upper-price solution toward
        # the lower-price solution to recover a useful primal allocation.
        lower_selected, _ = select(lower)
        current_units = pool_quantity.gather(-1, selected[..., None]).squeeze(-1)
        lower_units = pool_quantity.gather(-1, lower_selected[..., None]).squeeze(-1)
        current_cost = pair_cost.gather(-1, selected[..., None]).squeeze(-1)
        lower_cost = pair_cost.gather(-1, lower_selected[..., None]).squeeze(-1)
        increment = (lower_units - current_units).clamp_min(0)
        benefit = (current_cost - lower_cost).clamp_min(0)
        for pool, group in self.groups_by_pool:
            remaining = (
                available_capacity[:, pool] - allocated_usage[:, pool]
            ).clamp_min(0)
            amounts = increment[:, group]
            priority = benefit[:, group] / amounts.clamp_min(1e-8)
            priority = priority.masked_fill(amounts <= 1e-6, -1e9)
            order = priority.argsort(dim=1, descending=True, stable=True)
            ordered = amounts.gather(1, order)
            through = ordered.cumsum(1)
            admitted = (through <= remaining[:, None] + 1e-5) & (ordered > 1e-6)
            admitted = torch.zeros_like(admitted).scatter_(1, order, admitted)
            admitted &= binding[:, pool, None]
            selected[:, group] = torch.where(
                admitted, lower_selected[:, group], selected[:, group]
            )
        selected_units = pool_quantity.gather(-1, selected[..., None]).squeeze(-1)
        allocated_usage = self._pool_usage(selected_units)
        first = selected // choices
        second = selected % choices
        selected_first = first_quantity.gather(-1, first[..., None]).squeeze(-1)
        selected_second = second_quantity.gather(-1, second[..., None]).squeeze(-1)
        chosen = torch.zeros(batch, self.items + 1, device=graph.device)
        chosen.scatter_add_(
            1,
            self.pairs.flatten()[None].expand(batch, -1),
            torch.stack([selected_first, selected_second], -1).flatten(1),
        )
        result = fallback.clone()
        result[:, self.primary_actions] += chosen[:, : self.items]
        self.last_shadow_prices = shadow
        self.last_pool_usage = allocated_usage
        self.last_available_capacity = available_capacity
        self.statistics += torch.stack(
            [
                torch.ones((), device=graph.device),
                initial_usage.sum(),
                allocated_usage.sum(),
                (binding & self.has_groups[None]).sum(),
            ]
        ).double()
        return result.clamp_min(0)
