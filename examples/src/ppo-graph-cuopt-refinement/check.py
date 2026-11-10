# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused selected-policy checks: causality, reset, checkpoints, and time-limit reward."""

import copy
import tempfile
import unittest
from pathlib import Path

import torch
from env import ControlEnv
from information import business_view
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.state import SimState
from tensordict import TensorDict

from common.research_evaluation import load_components
from policy import RLPolicy, validate_checkpoint

ASSETS = Path(__file__).with_name("assets")


class SelectedPolicyChecks(unittest.TestCase):
    """Exercise contracts that matter to this retained policy, without a research campaign."""

    @classmethod
    def setUpClass(cls):
        """Load the packaged scenario and selected small checkpoint once."""
        torch.set_num_threads(1)
        cls.components = load_components("cpu")
        cls.state = torch.load(
            ASSETS / "selected.pt", map_location="cpu", weights_only=False
        )
        cls.params = cls.state["config"]["parameters"]

    def make_state(self):
        """Create a fresh native state with configured policy inputs."""
        c = self.components
        state = SimState.zeros(
            2,
            c.graph,
            c.lead_time_module.L_max,
            "cpu",
            initial_inventory_template=c.initial_inventory_template,
        )
        resolve_policy_inputs(
            state, c.graph, c.demand_sampler, c.lead_time_module, c.cost_module
        )
        return state

    def test_causal_inputs_and_reset(self):
        """Hidden arrival allocation and episode metadata cannot change observations/actions."""
        state = self.make_state()
        state.pipeline[..., 0] = 2
        changed = copy.deepcopy(state)
        changed.pipeline.zero_()
        changed.pipeline[..., -1] = 2
        changed.done.fill_(True)
        policies = [
            RLPolicy(self.components.graph, self.params, ASSETS / "selected.pt")
            for _ in range(2)
        ]
        with torch.no_grad():
            torch.testing.assert_close(
                policies[0].features(state),
                policies[1].features(changed),
                rtol=0,
                atol=0,
            )
            first = policies[0](state)
            torch.testing.assert_close(first, policies[1](changed), rtol=0, atol=0)
            policies[0].reset()
            torch.testing.assert_close(first, policies[0](state), rtol=0, atol=0)
        self.assertEqual(first.shape, (2, 24000))
        self.assertTrue(torch.isfinite(first).all() and (first >= 0).all())
        with self.assertRaises(AttributeError):
            _ = business_view(state).done

    def test_checkpoint_contract(self):
        """Reject superseded checkpoints instead of silently loading incompatible weights."""
        state = copy.deepcopy(self.state)
        state["config"]["training_contract"] = "old"
        with self.assertRaisesRegex(ValueError, "Superseded"):
            validate_checkpoint(state)
        state = copy.deepcopy(self.state)
        state["config"]["parameters"]["arrival_budget"] = 0.5
        with self.assertRaises(ValueError):
            validate_checkpoint(state)

    def test_continuing_time_limit(self):
        """Reward includes every native day and artificial cutoffs retain bootstrap observations."""
        with tempfile.TemporaryDirectory() as directory:
            env = ControlEnv(
                self.components,
                self.params,
                [dict(group_seed=1234, cutoff_days=2)],
                directory,
                batch=2,
                training_gamma=0.999,
            )
            try:
                env.reset()
                action = TensorDict({"action": torch.zeros(2, 54)}, batch_size=[2])
                for _ in range(2):
                    out = env._step(action)
                    torch.testing.assert_close(
                        out["reward"],
                        (self.params["reward_center"] - out["native_cost"]) / 20000,
                    )
                self.assertTrue(out["truncated"].all())
                self.assertFalse(out["terminated"].any())
                torch.testing.assert_close(
                    out["observation"], env.decoder.features(env.st)
                )
                self.assertEqual(env.decoder.day, 2)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
