# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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

from typing import Any, Self

import torch

from inventory_lab.config.policy import ObservationConstructionConfig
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

    ``raw_reward`` and optional KPI fields are declared in ``observation_spec``
    and start at zero on reset. KPI fields are present only with ``include_kpis=True``.
    """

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
        return cls(
            vec_env,
            seed=seed,
            include_kpis=include_kpis,
            run_type_checks=run_type_checks,
        )

    def __init__(
        self,
        vec_env: InventoryVecEnv,
        *,
        seed: int | None = None,
        include_kpis: bool = False,
        run_type_checks: bool = False,
    ) -> None:
        """Wrap a vector environment using TorchRL's normal initialization lifecycle."""
        self._vec = vec_env
        self._batch_size = torch.Size([vec_env.num_envs])
        self._pending_seed = seed
        self._include_kpis = include_kpis
        self._last_output: TensorDict | None = None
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
    def num_envs(self) -> int:
        return self._vec.num_envs

    @property
    def observation_dim(self) -> int:
        return self._vec.observation_dim

    @property
    def observation_config(self) -> ObservationConstructionConfig:
        """Authoritative policy-owned observation construction contract."""
        return self._vec.observation_config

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
            raw_reward=Unbounded(shape=scalar_shape, dtype=torch.float32, device=device),
            shape=self.batch_size,
            device=device,
        )
        if self._include_kpis:
            for key, value in self._build_kpi_fields({}).items():
                spec_type = Binary if value.dtype == torch.bool else Unbounded
                self.observation_spec[key] = spec_type(shape=value.shape, dtype=value.dtype, device=device)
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
        if tensordict is not None and "_reset" in tensordict:
            mask = tensordict["_reset"]
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
                raise ValueError("_reset must be a Boolean tensor")
            if mask.shape != (*self.batch_size, 1):
                raise ValueError(f"_reset must have shape {(*self.batch_size, 1)}")
            if mask.device != self.device:
                raise ValueError(f"_reset must be on the environment device {self.device}")
            # Classification is confined to this explicit reset boundary.
            if not bool(mask.all()):
                if bool(mask.any()):
                    raise ValueError(
                        "InventoryTorchRLEnv requires synchronized resets; mixed _reset masks are unsupported"
                    )
                if self._last_output is None:
                    raise ValueError("An all-false _reset requires an initialized environment; call reset() first")
                return self._last_output.clone()

        # Apply the constructor seed once; episode resets continue the stream.
        seed = self._pending_seed
        if tensordict is not None and "seed" in tensordict:
            seed = int(tensordict["seed"].reshape(-1)[0].item())

        obs, _info = self._vec.reset(seed=seed)
        self._pending_seed = None
        return self._reset_output(obs)

    def _reset_output(self, obs: torch.Tensor) -> TensorDict:
        false = torch.zeros((*self.batch_size, 1), dtype=torch.bool, device=self.device)
        data = TensorDict(
            {
                "observation": obs,
                "raw_reward": torch.zeros((*self.batch_size, 1), dtype=torch.float32, device=self.device),
                "done": false,
                "terminated": false.clone(),
                "truncated": false.clone(),
            },
            batch_size=self.batch_size,
            device=self.device,
        )
        if self._include_kpis:
            data.update(self._build_kpi_fields({}))
        self._last_output = data.clone(recurse=False)
        return data

    def _reset_proc_data(
        self, tensordict: TensorDictBase | None, tensordict_reset: TensorDict
    ) -> TensorDictBase:
        # EnvBase merges unselected rows from its input in place. Work on a
        # copy and supply omitted fields so mask-only no-ops retain actual
        # observations and terminal diagnostics instead of zero padding.
        if tensordict is not None:
            tensordict = tensordict.clone()
            for key in tensordict_reset.keys():  # noqa: SIM118 - TensorDict iterates rows.
                if key not in tensordict:
                    tensordict[key] = tensordict_reset[key]
        return super()._reset_proc_data(tensordict, tensordict_reset)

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
        result = TensorDict(data, batch_size=self.batch_size, device=self.device)
        # Retain only the latest output, without tensor copies in the step path.
        # The vector env has already autoreset at terminal steps, so these
        # diagnostics cannot be reconstructed from its current physical state.
        self._last_output = result.exclude("reward")
        return result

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
        if seed is not None:
            obs, _info = self._vec.reset(seed=seed)
            self._reset_output(obs)
        self._pending_seed = None
        return seed

    def close(self, *args: Any, **kwargs: Any) -> None:
        self._vec.close()
        self._last_output = None


__all__ = ["InventoryTorchRLEnv"]
