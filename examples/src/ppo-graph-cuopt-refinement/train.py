# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continue the selected cohort/refill actor with the original TorchRL PPO recipe."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from env import ControlEnv
from inventory_lab.sim.randomness import derive_rollout_group_seed
from model import models
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, ReplayBuffer, SamplerWithoutReplacement
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from common.evaluation import write_json
from common.research_evaluation import SOURCE_DIGEST, load_components
from policy import validate_checkpoint

ASSETS = Path(__file__).with_name("assets")


def main() -> None:
    """Resume retained ancestor weights with fresh Adam state, as in the selected trial."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, default=ASSETS / "checkpoint-ancestry/ancestor-01.pt"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if (
        min(
            cfg[k]
            for k in (
                "updates",
                "rollout",
                "batch",
                "epochs",
                "minibatch",
                "save_every",
            )
        )
        < 1
    ):
        raise ValueError("Training sizes must be positive")
    if not 0 < cfg["gamma"] < 1 or not 0 <= cfg["gae_lambda"] <= 1:
        raise ValueError("Invalid discount or GAE lambda")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    validate_checkpoint(state)
    components = load_components(args.device)
    params = {
        **state["config"]["parameters"],
        "std": cfg["std"],
        "reward_center": cfg["reward_center"],
    }
    actor, critic = models(args.device, std=cfg["std"])
    actor.load_state_dict(state["actor"])
    critic.load_state_dict(state["critic"])
    initial = {k: v.clone() for k, v in actor.state_dict().items()}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", cfg)
    if cfg["historical_streams"]:
        if cfg["batch"] != 128 or cfg["cutoff_days"] != [1400, 2800]:
            raise ValueError(
                "Historical training streams require batch 128 and cutoffs 1400..2800"
            )
        specs = [
            g
            for g in json.loads((ASSETS / "seeds.json").read_text())["groups"]
            if g["namespace"] == "training"
        ]
    else:
        # New smoke streams never consume or overwrite historical evaluation evidence.
        generator = torch.Generator().manual_seed(cfg["seed"])
        low, high = cfg["cutoff_days"]
        if not 0 < low <= high:
            raise ValueError("Invalid cutoff range")
        count = cfg["updates"] * cfg["rollout"] // low + 2
        specs = []
        for _ in range(count):
            rows = torch.randint(
                0, 2**31, (cfg["batch"],), generator=generator
            ).tolist()
            specs.append(
                dict(
                    group_seed=derive_rollout_group_seed(rows, cfg["batch"]),
                    cutoff_days=int(
                        torch.randint(low, high + 1, (1,), generator=generator)
                    ),
                )
            )
    env = ControlEnv(
        components,
        params,
        specs,
        args.output,
        batch=cfg["batch"],
        training_gamma=cfg["gamma"],
    )
    collector = Collector(
        env,
        actor,
        frames_per_batch=cfg["batch"] * cfg["rollout"],
        total_frames=cfg["batch"] * cfg["rollout"] * cfg["updates"],
        device=args.device,
        storing_device=args.device,
        reset_at_each_iter=False,
    )
    advantage = GAE(
        gamma=cfg["gamma"], lmbda=cfg["gae_lambda"], value_network=critic, time_dim=1
    )
    loss = ClipPPOLoss(
        actor,
        critic,
        clip_epsilon=0.2,
        entropy_bonus=True,
        entropy_coeff=cfg["entropy_coeff"],
        critic_coeff=0.5,
        normalize_advantage=True,
        loss_critic_type="smooth_l1",
    )
    optimizer = torch.optim.Adam(
        [
            {"params": actor.parameters(), "lr": cfg["actor_lr"]},
            {"params": critic.parameters(), "lr": cfg["lr"]},
        ]
    )
    replay = ReplayBuffer(
        storage=LazyTensorStorage(cfg["batch"] * cfg["rollout"], device=args.device),
        sampler=SamplerWithoutReplacement(),
        batch_size=min(cfg["minibatch"], cfg["batch"] * cfg["rollout"]),
    )
    try:
        for update, data in enumerate(collector, 1):
            optimizer.param_groups[0]["lr"] = (
                0.0 if update <= cfg["critic_warmup"] else cfg["actor_lr"]
            )
            data.set("steps_to_next_obs", data["next", "elapsed_days"])
            with torch.no_grad():
                advantage(data)
            replay.empty()
            replay.extend(data.reshape(-1))
            early = False
            for _ in range(cfg["epochs"]):
                for _ in range(max(1, len(replay) // replay.batch_size)):
                    values = loss(replay.sample())
                    objective = sum(
                        values[k]
                        for k in ("loss_objective", "loss_critic", "loss_entropy")
                    )
                    if not torch.isfinite(objective):
                        raise RuntimeError("Nonfinite PPO loss")
                    optimizer.zero_grad()
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(loss.parameters(), 1.0)
                    optimizer.step()
                    if (
                        float(
                            values.get("kl_approx", torch.tensor(0.0)).detach().mean()
                        )
                        > 0.03
                    ):
                        early = True
                        break
                if early:
                    break
            collector.update_policy_weights_()
            delta = (
                sum(
                    float((v - initial[k]).square().sum())
                    for k, v in actor.state_dict().items()
                )
                ** 0.5
            )
            record = dict(
                update=update,
                actor_l2_change=delta,
                native_daily_cost=float(data["next", "native_cost"].mean()),
                frames=update * cfg["batch"] * cfg["rollout"],
            )
            with (args.output / "learning.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            if update % cfg["save_every"] == 0 or update == cfg["updates"]:
                torch.save(
                    dict(
                        actor=actor.state_dict(),
                        critic=critic.state_dict(),
                        update=update,
                        scenario_source_digest=SOURCE_DIGEST,
                        config=dict(
                            parameters=params,
                            training_contract="audit-v2-continuing-time-limit",
                            recipe=cfg,
                        ),
                    ),
                    args.output / "policy.pt",
                )
        write_json(args.output / "completion.json", record)
        print(json.dumps(record))
    finally:
        collector.shutdown()


if __name__ == "__main__":
    main()
