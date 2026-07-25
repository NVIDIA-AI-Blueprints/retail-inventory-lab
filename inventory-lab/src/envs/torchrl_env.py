"""TorchRL adapter for the torch-native inventory vector environment.

This module is intentionally an adapter, not a second simulator. Transition,
reward, demand, lead-time, cost, and KPI semantics still live in the simulator
path consumed by :class:`inventory_lab.envs.vec_env.InventoryVecEnv`.

This adapter exists because a traditional Gymnasium-to-TorchRL wrapper is not
enough for ``InventoryVecEnv``. The vector env already represents ``B``
independent simulator worlds in the leading tensor dimension; a generic wrapper
would tend to treat that leading dimension as part of one large observation
instead of as the TorchRL batch size. ``InventoryTorchRLEnv`` preserves the
batched torch-native semantics, keeps tensors on the configured device, and
then exposes the result through TorchRL ``TensorDict``/``EnvBase`` APIs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import torch

from inventory_lab.config.experiment import ExperimentConfig
from inventory_lab.envs.actions import NonNegativityMethod
from inventory_lab.envs.factory import make_vec_env
from inventory_lab.envs.observations import ObservationConfig
from inventory_lab.envs.vec_env import InventoryVecEnv
from inventory_lab.sim.policy_inputs import PolicyInputProvider

try:
    from tensordict import TensorDict, TensorDictBase
    from torchrl.data import Binary, Composite, Unbounded
    from torchrl.envs import EnvBase
except ImportError as exc:  # pragma: no cover - exercised only without optional extra.
    raise ImportError(
        "TorchRL support requires the optional dependency extra: "
        "`uv run --directory inventory-lab --extra torchrl ...` or `pip install inventory-lab[torchrl]`."
    ) from exc


class InventoryTorchRLEnv(EnvBase):  # type: ignore[misc]
    """TensorDict/TorchRL view of ``InventoryVecEnv``.

    This class wraps the batched torch environment directly rather than wrapping
    a traditional Gymnasium env. That lets TorchRL see each row in the leading
    dimension as a parallel simulated world while avoiding NumPy/scalar
    round-trips in the rollout path.

    The adapter exposes TorchRL keys:

    - ``"observation"``: flat observation tensor, shape ``(B, obs_dim)``
    - ``"action"``: raw action tensor, shape ``(B, |F|)``
    - ``"reward"``: reward tensor, shape ``(B, 1)``
    - ``"raw_reward"``: untransformed simulator reward tensor, shape ``(B, 1)``
    - ``"done"``, ``"terminated"``, ``"truncated"``: boolean tensors,
      shape ``(B, 1)``
    - ``"kpi_*"``: terminal-step KPI tensors for Monte Carlo evaluation.
      ``"kpi_done"`` marks which rows contain valid KPI values.
    """

    def __init__(
        self,
        *,
        experiment: str | Path | ExperimentConfig,
        num_envs: int | None = None,
        episode_length: int | None = None,
        device: str | None = None,
        seed: int | None = None,
        obs_config: ObservationConfig | None = None,
        policy_input_provider: PolicyInputProvider | None = None,
        action_method: NonNegativityMethod | str | None = None,
        action_scale: float | None = None,
        action_round_to_int: bool | None = None,
        include_kpis: bool = False,
        run_type_checks: bool = False,
    ) -> None:
        vec_env = make_vec_env(
            experiment=experiment,
            num_envs=num_envs,
            episode_length=episode_length,
            device=device,
            seed=seed,
            obs_config=obs_config,
            policy_input_provider=policy_input_provider,
            action_method=action_method,
            action_scale=action_scale,
            action_round_to_int=action_round_to_int,
        )
        self._init_from_vec_env(
            vec_env,
            seed=seed,
            include_kpis=include_kpis,
            run_type_checks=run_type_checks,
        )

    @classmethod
    def from_vec_env(
        cls,
        vec_env: InventoryVecEnv,
        *,
        seed: int | None = None,
        include_kpis: bool = False,
        run_type_checks: bool = False,
    ) -> Self:
        """Wrap an existing ``InventoryVecEnv`` in the TorchRL adapter."""
        env = cls.__new__(cls)
        env._init_from_vec_env(
            vec_env,
            seed=seed,
            include_kpis=include_kpis,
            run_type_checks=run_type_checks,
        )
        return env

    def _init_from_vec_env(
        self,
        vec_env: InventoryVecEnv,
        *,
        seed: int | None,
        include_kpis: bool,
        run_type_checks: bool,
    ) -> None:
        self._vec = vec_env
        self._batch_size = torch.Size([vec_env.num_envs])
        self._last_seed = seed
        self._include_kpis = include_kpis
        self._num_retailers = int(vec_env.graph.retailer_mask.sum().item())
        self._num_skus = vec_env.graph.num_skus
        super().__init__(
            device=vec_env.device,
            batch_size=self._batch_size,
            run_type_checks=run_type_checks,
        )
        self._make_specs()

    @property
    def vec_env(self) -> Any:
        """Underlying ``InventoryVecEnv`` for graph/config introspection."""
        return self._vec

    @property
    def graph(self) -> Any:
        return self._vec.graph

    @property
    def experiment(self) -> Any:
        return self._vec.experiment

    @property
    def num_envs(self) -> int:
        return self._vec.num_envs

    @property
    def observation_dim(self) -> int:
        return self._vec.observation_dim

    @property
    def policy_input_provider(self) -> PolicyInputProvider | None:
        return self._vec.policy_input_provider

    @property
    def num_actions(self) -> int:
        return self._vec.num_actions

    @property
    def episode_length(self) -> int:
        return self._vec.episode_length

    def _make_specs(self) -> None:
        batch_shape = tuple(self.batch_size)
        obs_shape = (*batch_shape, self._vec.observation_dim)
        action_shape = (*batch_shape, self._vec.num_actions)
        scalar_shape = (*batch_shape, 1)
        device = self.device

        self.observation_spec = Composite(
            observation=Unbounded(
                shape=obs_shape,
                dtype=torch.float32,
                device=device,
            ),
            shape=self.batch_size,
            device=device,
        )
        # InventoryVecEnv accepts raw continuous actions and decodes them
        # internally, so the TorchRL action spec is intentionally unbounded.
        self.action_spec = Unbounded(
            shape=action_shape,
            dtype=torch.float32,
            device=device,
        )
        self.reward_spec = Unbounded(
            shape=scalar_shape,
            dtype=torch.float32,
            device=device,
        )
        self.done_spec = Composite(
            done=Binary(shape=scalar_shape, dtype=torch.bool, device=device),
            terminated=Binary(shape=scalar_shape, dtype=torch.bool, device=device),
            truncated=Binary(shape=scalar_shape, dtype=torch.bool, device=device),
            shape=self.batch_size,
            device=device,
        )

    def _reset(self, tensordict: TensorDictBase | None = None) -> TensorDict:
        seed = self._last_seed
        if tensordict is not None and "seed" in tensordict:
            seed = int(tensordict["seed"].reshape(-1)[0].item())
            self._last_seed = seed

        obs, _info = self._vec.reset(seed=seed)
        false = torch.zeros((*self.batch_size, 1), dtype=torch.bool, device=self.device)
        return TensorDict(
            {
                "observation": obs,
                "done": false,
                "terminated": false.clone(),
                "truncated": false.clone(),
            },
            batch_size=self.batch_size,
            device=self.device,
        )

    def _step(self, tensordict: TensorDictBase) -> TensorDict:
        action = tensordict["action"]
        obs, reward, terminated, truncated, info = self._vec.step(action)
        terminated = terminated.unsqueeze(-1)
        truncated = truncated.unsqueeze(-1)
        done = terminated | truncated
        data: dict[str, Any] = {
            "observation": obs,
            "reward": reward.unsqueeze(-1),
            "raw_reward": reward.unsqueeze(-1),
            "done": done,
            "terminated": terminated,
            "truncated": truncated,
        }
        if self._include_kpis:
            data.update(self._build_kpi_fields(info))
        return TensorDict(
            data,
            batch_size=self.batch_size,
            device=self.device,
        )

    def _build_kpi_fields(self, info: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Build fixed-shape rollout KPI fields from ``InventoryVecEnv`` info."""
        B = self._vec.num_envs
        N_ret = self._num_retailers
        K = self._num_skus
        device = self.device

        fields: dict[str, torch.Tensor] = {
            "kpi_done": torch.zeros((*self.batch_size, 1), dtype=torch.bool, device=device),
            "kpi_fill_rate": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_service_level": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_total_cost": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_holding_cost": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_lost_sales_cost": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_fixed_cost": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_variable_cost": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_shipping_cost": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_inventory_turns": torch.zeros(B, dtype=torch.float32, device=device),
            "kpi_cost_by_component": torch.zeros(B, 5, dtype=torch.float32, device=device),
            "kpi_fill_rate_by_node_sku": torch.zeros(B, N_ret, K, dtype=torch.float32, device=device),
            "kpi_stockout_rate_by_node_sku": torch.zeros(B, N_ret, K, dtype=torch.float32, device=device),
            "kpi_cumulative_lost_sales_by_node_sku": torch.zeros(B, N_ret, K, dtype=torch.float32, device=device),
            "kpi_cumulative_demand_by_node_sku": torch.zeros(B, N_ret, K, dtype=torch.float32, device=device),
        }

        if "kpis" not in info:
            return fields

        done_mask = info.get("done_mask")
        if isinstance(done_mask, torch.Tensor):
            fields["kpi_done"] = done_mask.to(device=device, dtype=torch.bool).unsqueeze(-1)

        for key in tuple(fields):
            if not key.startswith("kpi_") or key == "kpi_done":
                continue
            kpi_key = key.removeprefix("kpi_")
            value = info["kpis"].get(kpi_key)
            if isinstance(value, torch.Tensor) and value.shape == fields[key].shape:
                fields[key] = value.to(device=device, dtype=torch.float32)
        return fields

    def _set_seed(self, seed: int | None) -> int | None:
        self._last_seed = seed
        if seed is not None:
            self._vec.reset(seed=seed)
        return seed

    def close(self, *args: Any, **kwargs: Any) -> None:
        self._vec.close()


__all__ = ["InventoryTorchRLEnv"]
