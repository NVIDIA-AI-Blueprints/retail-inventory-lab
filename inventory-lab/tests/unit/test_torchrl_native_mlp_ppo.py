"""Tests for TorchRL-native PPO training helpers."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

EXAMPLE_PPO = (
    Path(__file__).resolve().parents[2] / "examples" / "mlp" / "ppo.py"
)
EXAMPLE_EVALUATE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "mlp"
    / "evaluate.py"
)
EXAMPLE_POLICY = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "mlp"
    / "policy"
    / "policy.py"
)
EXAMPLE_BUNDLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "mlp"
    / "policy"
    / "bundle.py"
)
EXPERIMENT_FIXTURE = (
    Path(__file__).resolve().parents[1] / "fixtures" / "experiment_trainable_tiny.yaml"
)


def _load_ppo_module() -> object:
    pytest.importorskip("torchrl")
    spec = importlib.util.spec_from_file_location(
        "torchrl_native_mlp_ppo_under_test",
        EXAMPLE_PPO,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {EXAMPLE_PPO}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


def _load_evaluate_module() -> object:
    pytest.importorskip("torchrl")
    sys.path.insert(0, str(EXAMPLE_EVALUATE.parent))
    spec = importlib.util.spec_from_file_location(
        "torchrl_native_mlp_evaluate_under_test",
        EXAMPLE_EVALUATE,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {EXAMPLE_EVALUATE}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


def _load_policy_module() -> object:
    pytest.importorskip("torchrl")
    sys.path.insert(0, str(EXAMPLE_POLICY.parents[1]))
    return importlib.import_module("policy.policy")


def _load_bundle_module() -> object:
    pytest.importorskip("torchrl")
    sys.path.insert(0, str(EXAMPLE_BUNDLE.parents[1]))
    return importlib.import_module("policy.bundle")


def test_trainer_metrics_logs_completed_episode_raw_return() -> None:
    ppo = _load_ppo_module()
    tensordict = pytest.importorskip("tensordict")
    from inventory_lab.distributed import DistInfo

    metrics = ppo.PPOTrainerMetrics(  # pyright: ignore[reportAttributeAccessIssue]
        dist_info=DistInfo(),
        log_every_updates=1,
        updates=1,
        stepper=SimpleNamespace(optimizer_steps=32, stopped_for_kl=False),
    )
    batch = tensordict.TensorDict(
        {
            ("next", "reward"): torch.tensor(
                [[[1.0], [2.0], [3.0]], [[10.0], [20.0], [30.0]]]
            ),
            ("next", "raw_reward"): torch.tensor(
                [[[-1.0], [-2.0], [-3.0]], [[-10.0], [-20.0], [-30.0]]]
            ),
            ("next", "done"): torch.tensor(
                [[[False], [True], [False]], [[False], [False], [True]]]
            ),
        },
        batch_size=(2, 3),
    )
    loss_values = tensordict.TensorDict(
        {
            "loss_objective": torch.tensor(0.1),
            "loss_critic": torch.tensor(0.2),
            "loss_entropy": torch.tensor(-0.3),
            "kl_approx": torch.tensor(0.01),
            "clip_fraction": torch.tensor(0.25),
        },
        batch_size=(),
    )

    metrics.record_rollout(batch)
    logged = metrics.log_update(optim_steps=32, loss_values=loss_values)

    assert logged is not None
    assert logged["reward/mean"] == pytest.approx(11.0)
    assert logged["reward/raw_mean"] == pytest.approx(-11.0)
    assert logged["reward/total"] == pytest.approx(66.0)
    assert logged["reward/raw_total"] == pytest.approx(-66.0)
    assert logged["episode/count"] == pytest.approx(2.0)
    assert logged["episode/mean_return"] == pytest.approx(31.5)
    assert logged["episode/mean_raw_return"] == pytest.approx(-31.5)
    assert logged["episode/mean_length"] == pytest.approx(2.5)
    assert logged["ppo/nonfinite_stop"] == pytest.approx(0.0)


def test_clamp_log_std_params_projects_parameter() -> None:
    ppo = _load_ppo_module()
    param = torch.nn.Parameter(torch.tensor([-100.0, 0.5, 100.0]))

    ppo._clamp_log_std_params(  # pyright: ignore[reportAttributeAccessIssue]
        [param],
        log_std_min=-2.0,
        log_std_max=1.5,
    )

    assert param.detach().tolist() == pytest.approx([-2.0, 0.5, 1.5])


def test_checkpoint_saver_preserves_last_finite_snapshot(tmp_path: Path) -> None:
    ppo = _load_ppo_module()
    from inventory_lab.distributed import DistInfo

    state = {"weight": torch.tensor([1.0])}
    trainer = SimpleNamespace(state_dict=lambda: state)
    checkpoint_path = tmp_path / "trainer.pt"
    callback_calls = []
    saver = ppo.TrainerCheckpointSaver(  # pyright: ignore[reportAttributeAccessIssue]
        trainer=trainer,
        checkpoint_path=checkpoint_path,
        checkpoint_every_updates=1,
        updates=2,
        dist_info=DistInfo(),
        on_checkpoint_saved=lambda saved_state, latest, update_path, update: callback_calls.append(
            (saved_state["weight"].item(), latest, update_path, update)
        ),
    )

    saver(optim_steps=0, loss_values=None)
    state = {"weight": torch.tensor([float("nan")])}
    saver(optim_steps=0, loss_values=None)

    latest = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    first = torch.load(
        tmp_path / "trainer_update_000001.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert latest["weight"].item() == pytest.approx(1.0)
    assert first["weight"].item() == pytest.approx(1.0)
    assert not (tmp_path / "trainer_update_000002.pt").exists()
    assert callback_calls == [
        (
            1.0,
            checkpoint_path,
            tmp_path / "trainer_update_000001.pt",
            1,
        )
    ]


def test_shared_scenario_checkpoint_collects_all_ranks_but_only_writer_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ppo = _load_ppo_module()
    from inventory_lab.distributed import DistInfo

    collective_calls: list[float] = []

    def record_collective(local_flag: torch.Tensor) -> torch.Tensor:
        collective_calls.append(float(local_flag.item()))
        return local_flag.new_tensor(2.0)

    monkeypatch.setattr(ppo, "allreduce_sum", record_collective)
    checkpoint_path = tmp_path / "shared-trainer.pt"
    callback_ranks: list[int] = []

    for rank, write_checkpoint in ((1, False), (0, True)):
        state = {"weight": torch.tensor([float(rank)])}
        saver = ppo.TrainerCheckpointSaver(  # pyright: ignore[reportAttributeAccessIssue]
            trainer=SimpleNamespace(state_dict=lambda state=state: state),
            checkpoint_path=checkpoint_path,
            checkpoint_every_updates=1,
            updates=1,
            dist_info=DistInfo(
                rank=rank,
                world_size=2,
                local_rank=rank,
                is_distributed=True,
            ),
            write_checkpoint=write_checkpoint,
            on_checkpoint_saved=lambda *_args, rank=rank: callback_ranks.append(rank),
        )
        saver(optim_steps=0, loss_values=None)

    assert collective_calls == [1.0, 1.0]
    assert callback_ranks == [0]
    assert torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )["weight"].item() == pytest.approx(0.0)
    assert (
        torch.load(
            tmp_path / "shared-trainer_update_000001.pt",
            map_location="cpu",
            weights_only=False,
        )["weight"].item()
        == pytest.approx(0.0)
    )


def test_native_policy_replays_checkpointed_observation_clip() -> None:
    tensordict = pytest.importorskip("tensordict")
    from inventory_lab.training.normalization import normalize_and_clip_transform_from_state

    transform = normalize_and_clip_transform_from_state(
        {
            "running_mean_std": {
                "mean": torch.zeros(2),
                "var": torch.ones(2),
                "count": torch.tensor(100_000),
            },
            "clip": {
                "low": torch.tensor(-0.5),
                "high": torch.tensor(0.5),
            }
        },
        in_key="observation",
        feature_ndim=1,
        device=torch.device("cpu"),
    )
    assert transform is not None
    batch = tensordict.TensorDict(
        {"observation": torch.tensor([[100.0, -100.0]])},
        batch_size=(1,),
    )

    transformed = transform(batch)

    torch.testing.assert_close(
        transformed["observation"],
        torch.tensor([[0.5, -0.5]]),
    )


def test_native_bundle_exports_running_mean_std_observation_stats() -> None:
    bundle_module = _load_bundle_module()

    from inventory_lab.config.experiment import load_experiment
    from inventory_lab.envs import make_torchrl_env, transform_torchrl_training_env

    experiment = load_experiment(EXPERIMENT_FIXTURE)
    base_env = make_torchrl_env(
        experiment=experiment,
        num_envs=2,
        device="cpu",
        seed=experiment.metadata.seed,
    )
    env = transform_torchrl_training_env(
        base_env,
        training=experiment.training.training,
    )
    try:
        td = env.reset()
        td["action"] = torch.zeros(2, base_env.num_actions)
        env.step(td)
        context = bundle_module.context_from_env(base_env)  # pyright: ignore[reportAttributeAccessIssue]
        state = bundle_module._observation_transform_state_from_trainer(  # pyright: ignore[reportAttributeAccessIssue]
            {"collector": {"env_state_dict": env.state_dict()}},
            context=context,
        )

        assert state is not None
        stats = state["running_mean_std"]
        assert stats["mean"].shape == (base_env.observation_dim,)
        assert stats["var"].shape == (base_env.observation_dim,)
        assert stats["count"].item() > 0
    finally:
        env.close()


def test_native_policy_bundle_file_and_mapping_match(tmp_path: Path) -> None:
    policy_module = _load_policy_module()
    bundle_module = _load_bundle_module()
    from policy.model import make_actor_critic

    from inventory_lab.config.experiment import load_experiment
    from inventory_lab.envs import make_training_observation_config, make_vec_env

    experiment = load_experiment(EXPERIMENT_FIXTURE)
    env = make_vec_env(
        experiment=experiment,
        num_envs=2,
        device="cpu",
        obs_config=make_training_observation_config(experiment),
        action_scale=experiment.training.action.scale,
        action_round_to_int=experiment.training.action.round_to_int,
    )
    try:
        actor_critic = make_actor_critic(
            obs_dim=env.observation_dim,
            action_dim=env.num_actions,
            hidden_sizes=experiment.training.policy.hidden_sizes,
            activation=experiment.training.policy.activation,
            device="cpu",
            log_std_min=experiment.training.training.log_std_min,
            log_std_max=experiment.training.training.log_std_max,
        )
        full_checkpoint = {
            "collector": {
                "policy_state_dict": actor_critic.get_policy_operator().state_dict(),
                "env_state_dict": {},
            }
        }
        bundle_path = tmp_path / "native_mlp_policy_bundle.pt"
        bundle_module.save_policy_bundle(  # pyright: ignore[reportAttributeAccessIssue]
            full_checkpoint,
            bundle_path,
            env=env,
        )
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        assert "graph_contract" in bundle
        assert bundle["schema_version"] == 2
        assert bundle["policy_input_features"]["order"] == [
            "demand_mu",
            "demand_sigma",
            "lead_time_mu",
            "lead_time_sigma",
            "holding",
            "lost_sales_penalty",
            "fixed_order",
            "variable_order",
            "shipping",
        ]
        assert bundle["policy_input_features"]["dimension"] > 0
        assert bundle["model_config"]["obs_dim"] == env.observation_dim
        with pytest.raises(ValueError, match="policy bundle"):
            policy_module.NativeMLPPolicy.from_checkpoint(  # pyright: ignore[reportAttributeAccessIssue]
                full_checkpoint,
                stochastic=False,
            )
        partial_bundle_path = tmp_path / "partial_native_mlp_policy_bundle.pt"
        partial_bundle = dict(bundle)
        partial_bundle.pop("graph_contract")
        torch.save(partial_bundle, partial_bundle_path)
        with pytest.raises(ValueError, match="graph_contract"):
            policy_module.NativeMLPPolicy.from_checkpoint(  # pyright: ignore[reportAttributeAccessIssue]
                partial_bundle_path,
                stochastic=False,
            )
        env.reset()

        mapping_policy = policy_module.NativeMLPPolicy.from_checkpoint(  # pyright: ignore[reportAttributeAccessIssue]
            bundle,
            stochastic=False,
        )
        bundle_policy = policy_module.NativeMLPPolicy.from_checkpoint(  # pyright: ignore[reportAttributeAccessIssue]
            bundle_path,
            stochastic=False,
        )

        torch.testing.assert_close(
            mapping_policy.raw_action(env.state),
            bundle_policy.raw_action(env.state),
        )
        torch.testing.assert_close(
            mapping_policy(env.state),
            bundle_policy(env.state),
        )
    finally:
        env.close()


def test_short_ppo_update_uses_mandatory_policy_input_observation() -> None:
    ppo = _load_ppo_module()
    _load_policy_module()
    from policy.model import make_actor_critic

    from inventory_lab.config.experiment import load_experiment
    from inventory_lab.envs import make_torchrl_env

    experiment = load_experiment(EXPERIMENT_FIXTURE)
    env = make_torchrl_env(
        experiment=experiment,
        num_envs=2,
        episode_length=2,
        device="cpu",
        seed=experiment.metadata.seed,
    )
    actor_critic = make_actor_critic(
        obs_dim=env.observation_dim,
        action_dim=env.num_actions,
        hidden_sizes=experiment.training.policy.hidden_sizes,
        activation=experiment.training.policy.activation,
        device="cpu",
        log_std_min=experiment.training.training.log_std_min,
        log_std_max=experiment.training.training.log_std_max,
    )
    collector, advantage, loss_module, optimizer = ppo.make_ppo_training_stack(  # pyright: ignore[reportAttributeAccessIssue]
        env=env,
        actor_critic=actor_critic,
        training=experiment.training.training,
        optimizer_config=experiment.training.optimizer,
        frames_per_batch=4,
        total_frames=4,
        device="cpu",
    )
    try:
        batch = next(iter(collector))
        assert batch["observation"].shape[-1] == env.observation_dim
        assert env.observation_dim > (
            2 * env.graph.num_nodes * env.graph.num_skus
            + int(env.graph.retailer_mask.sum().item()) * env.graph.num_skus
            + 1
        )
        advantage(batch)
        losses = loss_module(batch.reshape(-1))
        total_loss = losses["loss_objective"] + losses["loss_critic"]
        if "loss_entropy" in losses:
            total_loss = total_loss + losses["loss_entropy"]
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()
        assert torch.isfinite(total_loss)
    finally:
        collector.shutdown()
        env.close()
