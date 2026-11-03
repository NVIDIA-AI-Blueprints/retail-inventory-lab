# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded smoke for direct scenario/protocol baseline SS policy evaluation."""

from __future__ import annotations

from pathlib import Path

import yaml

from inventory_lab.config import BaselineSSPolicyConfig, EvaluationProtocol, RuntimeConfig, load_scenario_components
from inventory_lab.evaluation import build_scenario_manifest, run_scenario_evaluation, save_results
from inventory_lab.policies import build_policy

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "configs"


def test_baseline_ss_standalone_inputs_execute_and_write_manifest(tmp_path: Path) -> None:
    policy_config = BaselineSSPolicyConfig.model_validate(
        yaml.safe_load((EXAMPLES / "policies/baseline_ss.yaml").read_text())
    )
    protocol = EvaluationProtocol.model_validate(
        yaml.safe_load((EXAMPLES / "evaluation/smoke.yaml").read_text())
    )
    runtime = RuntimeConfig(device="cpu", num_envs=2, world_size=1)
    components = load_scenario_components("constrained_economic_sku_classes", device="cpu")
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=build_policy(policy_config, components.graph),
        runtime=runtime,
        evaluation_protocol=protocol,
        horizon=protocol.warmup_steps + protocol.measurement_steps,
        retain_rollout_results=False,
    )
    output = save_results(
        result,
        output_dir=tmp_path,
        manifest=build_scenario_manifest(
            scenario_components=components,
            execution_identity=result.metadata["execution_identity"],
            runtime=runtime,
            evaluation_protocol=protocol,
            base_seed=42,
            horizon=protocol.warmup_steps + protocol.measurement_steps,
        ),
    )
    assert output is not None
    assert (output / "manifest.json").is_file()
    assert (output / "execution_identity.json").is_file()
