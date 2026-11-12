# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actual count demand and lane-day PMFs: moments, replay, identity and pipelines."""

import shutil
from dataclasses import replace
from math import sqrt
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from inventory_lab.config import ActualDemandConfig, ActualLeadTimeConfig, RuntimeConfig
from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
from inventory_lab.config.scenario import ScenarioReference, scenario_components_digest
from inventory_lab.envs.factory import make_scenario_vec_env
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import configured_policy_inputs, resolve_policy_inputs
from inventory_lab.sim.randomness import make_named_generator
from inventory_lab.sim.rollout import run_rollout
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step
from tests.scenario_fixtures import load_test_scenario_components


def demand_config(mean=0.1, std=0.12**0.5, **changes):
    raw = {
        "family": "negative_binomial",
        "nonnegative_projection": "clamp_zero",
        "integer_projection": "round",
        "target_nodes": {"retailer_0": {"per_sku": {1001: {"mean": mean, "std": std}}}},
    }
    raw.update(changes)
    return ActualDemandConfig.model_validate(raw)


def lead_config(pmf=None, **changes):
    raw = {
        "family": "categorical",
        "mode": "stochastic",
        "bucket_semantics": "discrete_arrival_buckets",
        "integer_projection": "round",
        "sampling_scope": "edge_day",
        "clamp_min": 1,
        "clamp_max": 14,
        "edge_groups": {
            lane: {"probabilities": {1: 0.85, 2: 0.12, 4: 0.03} if pmf is None else pmf}
            for lane in ("INBOUND", "DELIVERY", "TRANSFER")
        },
    }
    raw.update(changes)
    return ActualLeadTimeConfig.model_validate(raw)


@pytest.fixture
def components(tmp_path, device):
    # Exercise YAML parsing, consistency checks, construction and identity as a
    # consumer does, without shipping a second example scenario in Phase 1.
    source = Path(__file__).resolve().parents[2] / "tests/fixtures/scenarios/baseline"
    bundle = tmp_path / "new-families"
    shutil.copytree(source, bundle)
    raw = yaml.safe_load((bundle / "demand.yaml").read_text())
    raw["family"] = "negative_binomial"
    for node in raw["target_nodes"].values():
        for params in node["per_sku"].values():
            params["std"] = sqrt(params["mean"] + params["mean"] ** 2 / 4)
    (bundle / "demand.yaml").write_text(yaml.safe_dump(raw))
    (bundle / "lead_time.yaml").write_text(yaml.safe_dump(lead_config().model_dump(exclude_none=True)))
    return load_test_scenario_components(
        ScenarioReference(path="new-families"),
        workspace_root=tmp_path,
        device=device,
    )


@pytest.mark.parametrize("mean,std", [(1, 1), (5, 1), (0, 1), (-1, 1), (1, float("inf"))])
def test_negative_binomial_rejects_invalid_authored_moments(mean, std):
    with pytest.raises(ValidationError):
        demand_config(mean, std)


@pytest.mark.parametrize("projection", ["floor", "ceil"])
def test_negative_binomial_rejects_other_projection(projection):
    with pytest.raises(ValidationError, match="requires integer_projection"):
        demand_config(integer_projection=projection)


@pytest.mark.parametrize("mean,std", [(1, 1.000000001), (1e20, 2e20), (1e-30, 1e-10)])
def test_negative_binomial_rejects_nonexecutable_derived_float32(components, mean, std):
    with pytest.raises(ValueError, match="finite positive float32"):
        DemandSampler(demand_config(mean, std), components.graph, components.device)


@pytest.mark.parametrize(
    "pmf",
    [
        {},
        {0: 1},
        {-1: 1},
        {15: 1},
        {1.5: 1},
        {True: 1},
        {"1": 1},
        {1: -0.1, 2: 1.1},
        {1: float("nan")},
        {1: float("inf")},
        {1: 1e308, 2: 1e308},
        {1: 0.9},
        {1: 0.5, 2: 0.500002},
    ],
)
def test_categorical_rejects_invalid_pmfs(pmf):
    with pytest.raises(ValidationError):
        lead_config(pmf)


@pytest.mark.parametrize(
    "changes",
    [
        {"sampling_scope": "edge_sku_day"},
        {"mode": "fixed"},
        {"integer_projection": "floor"},
        {"clamp_max": None},
        {"clamp_min": 2},
        {"edge_groups": {"INBOUND": {"mean": 1, "probabilities": {1: 1}}}},
        {"edge_groups": {"INBOUND": {"std": 0, "probabilities": {1: 1}}}},
        {"edge_overrides": {"E-1": {"mean": 1}}},
        {"edge_overrides": {"E-1": {}}},
    ],
)
def test_categorical_rejects_mixed_or_missing_family_fields(changes):
    with pytest.raises(ValidationError):
        lead_config(**changes)


@pytest.mark.parametrize("family,mode", [("normal", "stochastic"), ("deterministic", "fixed")])
def test_old_lead_families_reject_probabilities(family, mode):
    with pytest.raises(ValidationError):
        lead_config(family=family, mode=mode)


@pytest.mark.parametrize("mean,r", [(0.1, 0.5), (4.5, 4), (15, 12)])
def test_negative_binomial_statistics_support_and_scratch(components, mean, r):
    variance = mean + mean**2 / r
    sampler = DemandSampler(demand_config(mean, sqrt(variance)), components.graph, components.device)
    count = 65536
    generator = torch.Generator(device=components.device).manual_seed(8127)
    scratch = torch.full((count, 2, 10), float("nan"), device=components.device)
    actual = sampler.sample(count, generator, out=scratch)
    reference = sampler.sample(count, torch.Generator(device=components.device).manual_seed(8127))
    assert torch.equal(actual, reference)
    assert actual.shape == (count, 2, 10)
    assert actual.device == components.graph.device and actual.dtype == torch.float32
    assert (actual >= 0).all() and torch.equal(actual, actual.round())
    assert (actual[:, 1] == 0).all() and (actual[:, 0, 1:] == 0).all()
    retained = actual.clone()
    sampler.sample(count, generator, out=scratch)
    assert torch.equal(actual, retained)  # output survives caller scratch reuse
    values = actual[:, 0, 0].double()
    # NB fourth central moment from cumulants; six standard errors for both
    # mean and variance, independent of the implementation's resolved tensors.
    fourth = variance * (1 + 6 * mean / r + 6 * (mean / r) ** 2) + 3 * variance**2
    assert values.mean().item() == pytest.approx(mean, abs=6 * sqrt(variance / count))
    assert values.var().item() == pytest.approx(variance, abs=6 * sqrt((fourth - variance**2) / count))
    assert sampler.mu[0, 0].item() == pytest.approx(mean)
    assert sampler.sigma[0, 0].item() == pytest.approx(sqrt(variance))


def test_negative_binomial_scalar_and_independent_sku_draws(components):
    cfg = demand_config(target_nodes={"retailer_0": {"mean": 2, "std": 2}})
    sampler = DemandSampler(cfg, components.graph, components.device)
    draws = sampler.sample(32768, make_named_generator(91, "demand", components.device))
    x, y = draws[:, 0, 0].double() - 2, draws[:, 0, 1].double() - 2
    assert abs((x * y).mean().item()) < 6 * 4 / sqrt(len(x))
    assert (sampler.mu[0] == 2).all()


def test_categorical_statistics_moments_and_sku_sharing(components):
    pmf = {1: 0.85, 2: 0.12, 4: 0.03}
    module = components.lead_time_module
    count = 65536
    gen = make_named_generator(71, "actual_lead_time", components.device)
    actual, clipped = module.sample_edge_day(count, gen)
    expected_mean = 1.21
    variance = sum(p * (day - expected_mean) ** 2 for day, p in pmf.items())
    fourth = sum(p * (day - expected_mean) ** 4 for day, p in pmf.items())
    values = actual[:, 0].double()
    assert values.mean().item() == pytest.approx(expected_mean, abs=6 * sqrt(variance / count))
    assert values.var().item() == pytest.approx(variance, abs=6 * sqrt((fourth - variance**2) / count))
    for day, probability in pmf.items():
        observed = (values == day).double().mean().item()
        assert observed == pytest.approx(probability, abs=6 * sqrt(probability * (1 - probability) / count))
    assert not clipped.any()
    assert actual.dtype == torch.int64 and actual.device == components.graph.device
    torch.testing.assert_close(module.mu_e, torch.full_like(module.mu_e, expected_mean))
    torch.testing.assert_close(module.sigma_e, torch.full_like(module.sigma_e, sqrt(variance)))
    # Independent lanes, shared SKUs. Test the compact and legacy scratch shapes.
    centered = actual[:, :2].double() - expected_mean
    assert abs(centered.prod(dim=1).mean().item()) < 6 * variance / sqrt(count)
    for shape in ((count, 7), (count, 7, 10)):
        expanded = module.sample(
            count,
            make_named_generator(71, "actual_lead_time", components.device),
            out=torch.empty(shape, device=components.device),
        )
        assert torch.equal(expanded, actual.unsqueeze(-1).expand(count, 7, 10))
    assert not torch.equal(actual, module.sample_edge_day(count, gen)[0])


def test_categorical_override_replaces_pmf_and_normalizes_accepted_error(components):
    cfg = lead_config({1: 0.5, 3: 0.5000005}, edge_overrides={"E-1": {"probabilities": {2: 1, 14: 0}}})
    module = LeadTimeModule(cfg, components.graph, components.device)
    draws = module.sample(128, make_named_generator(7, "actual_lead_time", components.device))
    edge = components.graph.edge_id_to_idx["E-1"]
    assert (draws[:, edge] == 2).all()
    assert module.mu_e[edge] == 2 and module.sigma_e[edge] == 0
    expected = (0.5 + 3 * 0.5000005) / 1.0000005
    others = torch.arange(7, device=components.device) != edge
    torch.testing.assert_close(module.mu_e[others], torch.full_like(module.mu_e[others], expected))
    assert module.L_max == 14


@pytest.mark.parametrize("delay", [1, 3])
@pytest.mark.parametrize("buffered", [False, True])
def test_deterministic_categorical_arrives_after_exact_delay(components, delay, buffered):
    graph, sampler = components.graph, components.demand_sampler
    module = LeadTimeModule(lead_config({delay: 1}), graph, components.device)
    state = SimState.zeros(2, graph, module.L_max, components.device)
    resolve_policy_inputs(state, graph, sampler, module, components.cost_module)
    buffers = StepBuffers.create(2, graph, module.L_max, components.device) if buffered else None
    action = torch.zeros((2, graph.num_actions), device=components.device)
    # Supplier -> warehouse avoids endogenous store demand in the arrival oracle.
    edge = graph.edge_id_to_idx["E-1"]
    sku = int(graph.action_sku[torch.where(graph.action_edge == edge)[0][0]])
    line = torch.where((graph.action_edge == edge) & (graph.action_sku == sku))[0][0]
    action[:, line] = 17
    destination = graph.edge_dst[edge]
    for time in range(delay + 1):
        step(
            state,
            action if time == 0 else torch.zeros_like(action),
            graph,
            sampler,
            module,
            episode_length=delay + 2,
            buffers=buffers,
            generator=make_named_generator(time, "demand", components.device),
        )
        assert (state.inventory[:, destination, sku] == (17 if time == delay else 0)).all()
        if time < delay:
            assert (state.pipeline[:, edge, sku, delay - time - 1] == 17).all()


@pytest.mark.parametrize(
    "field", ["_gamma_shape", "_gamma_scale", "_categorical_days", "_categorical_probabilities", "_categorical_cdf"]
)
def test_execution_identity_covers_every_new_sampling_tensor(components, field):
    before = scenario_components_digest(components)
    owner = components.demand_sampler if field.startswith("_gamma") else components.lead_time_module
    tensor = getattr(owner, field)
    tensor.view(-1)[0] += 1
    assert scenario_components_digest(components) != before


def test_execution_identity_distinguishes_equal_moment_pmfs(components):
    # Symmetric laws with exactly equal mean=3 and variance=1.
    first = LeadTimeModule(lead_config({2: 0.5, 4: 0.5}), components.graph, components.device)
    second = LeadTimeModule(lead_config({1: 0.125, 3: 0.75, 5: 0.125}), components.graph, components.device)
    assert torch.equal(first.mu_e, second.mu_e) and torch.equal(first.sigma_e, second.sigma_e)
    assert scenario_components_digest(replace(components, lead_time_module=first)) != scenario_components_digest(
        replace(components, lead_time_module=second)
    )


def test_configured_forecasts_and_environment_replay(components):
    env = make_scenario_vec_env(
        scenario=components,
        runtime=RuntimeConfig(device=components.device, num_envs=2),
        horizon=3,
        base_seed=812,
        observation=ObservationConstructionConfig(time_scale_steps=3),
        action_decoder=ActionConfig(),
    )

    def run():
        obs, _ = env.reset(seed=812)
        assert torch.isfinite(obs).all() and obs.device == components.graph.device
        inputs = configured_policy_inputs(
            env.state, components.demand_sampler, components.lead_time_module, components.cost_module
        )
        assert torch.equal(inputs.demand_forecast.mu[0], components.demand_sampler.mu)
        assert torch.equal(inputs.demand_forecast.sigma[0], components.demand_sampler.sigma)
        torch.testing.assert_close(inputs.lead_time_forecast.mu, torch.full_like(inputs.lead_time_forecast.mu, 1.21))
        results = []
        for _ in range(3):
            obs, reward, done, _, _ = env.step(torch.ones((2, env.num_actions), device=components.device))
            assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
            assert torch.equal(env.state.policy_inputs.demand_forecast.mu, inputs.demand_forecast.mu)
            results.append((obs.clone(), reward.clone(), done.clone()))
        return results

    first, second = run(), run()
    for left, right in zip(first, second, strict=True):
        for a, b in zip(left, right, strict=True):
            assert torch.equal(a, b)
    env.close()


def test_new_families_named_rollout_replays_multicycle(components):
    def run():
        return run_rollout(
            num_envs=2,
            num_episodes=3,
            episode_horizon=4,
            seeds=[51, 52, 53],
            device=components.device,
            graph=components.graph,
            policy=lambda state: torch.ones((2, components.graph.num_actions), device=components.device),
            demand_sampler=components.demand_sampler,
            lead_time_module=components.lead_time_module,
            cost_module=components.cost_module,
            store_trajectories=True,
            initial_inventory_template=components.initial_inventory_template,
        )

    first, second = run(), run()
    assert first.num_episodes == 3
    for key in first.trajectories:
        assert torch.equal(first.trajectories[key], second.trajectories[key])


@pytest.mark.gpu
def test_new_family_sampling_has_no_cuda_sync_or_host_transfers(components):
    if components.device == "cpu":
        pytest.skip("CUDA profiler case")
    from tests.profiler_helpers import assert_profile_range_has_no_sync_or_d2h

    demand, lead = components.demand_sampler, components.lead_time_module
    dgen = make_named_generator(8, "demand", components.device)
    lgen = make_named_generator(8, "actual_lead_time", components.device)
    scratch_d = torch.empty((4, 2, 10), device=components.device)
    scratch_l = torch.empty((4, 7), device=components.device)
    for _ in range(3):
        demand.sample(4, dgen, scratch_d)
        lead.sample_edge_day(4, lgen, scratch_l)
    torch.cuda.synchronize()
    with (
        torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile,
        torch.profiler.record_function("new-family-samples"),
    ):
        demand.sample(4, dgen, scratch_d)
        lead.sample_edge_day(4, lgen, scratch_l)
    assert_profile_range_has_no_sync_or_d2h(profile.events(), "new-family-samples", require_cuda_activity=True)


def test_buffered_and_unbuffered_transitions_match(components):
    graph = components.graph
    states = [SimState.zeros(2, graph, 14, components.device, components.initial_inventory_template) for _ in range(2)]
    generators = [torch.Generator(device=components.device).manual_seed(111) for _ in range(2)]
    scratch = StepBuffers.create(2, graph, 14, components.device)
    action = torch.full((2, graph.num_actions), 20.0, device=components.device)
    for state in states:
        resolve_policy_inputs(
            state, graph, components.demand_sampler, components.lead_time_module, components.cost_module
        )
    for _ in range(4):
        for state, generator, buffers in zip(states, generators, (None, scratch), strict=True):
            step(
                state,
                action,
                graph,
                components.demand_sampler,
                components.lead_time_module,
                episode_length=4,
                cost_module=components.cost_module,
                generator=generator,
                buffers=buffers,
            )
        for field in ("inventory", "pipeline", "demand", "costs", "cumulative_cost", "realized_shipments"):
            assert torch.equal(getattr(states[0], field), getattr(states[1], field))
