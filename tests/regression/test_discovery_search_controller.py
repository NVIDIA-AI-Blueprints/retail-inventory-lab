"""Discovery search-controller interface and mutation-scope tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.experiment import load_experiment
from inventory_lab.discovery.candidates import CandidateContext, CandidateRolloutAdapter
from inventory_lab.discovery.evaluator import (
    _action_decode_settings,
    map_training_failure,
    run_discover_evaluate,
)
from inventory_lab.discovery.representations import decode_candidate_action
from inventory_lab.envs.actions import NonNegativityMethod
from inventory_lab.envs.observations import ObservationConfig, compute_obs_dim
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.state import SimState

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_CSV_DIR = REPO_ROOT / "configs" / "networks" / "baseline_structure"


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _seed_bundle(
    tmp_path: Path,
    *,
    name: str,
    split: str,
    visible: bool,
    seeds: list[int],
) -> Path:
    return _write_yaml(
        tmp_path / f"{name}.yaml",
        {
            "name": name,
            "split": split,
            "candidate_visible": visible,
            "common_random_numbers": True,
            "deterministic_stream_replay": True,
            "seed_ids": seeds,
            "num_envs": 2,
            "episode_horizon": 2,
        },
    )


def _discovery_config(
    tmp_path: Path,
    *,
    family: str = "direct_policy",
    representations: list[str] | None = None,
    mutation_scope: list[str] | None = None,
) -> Path:
    search = _seed_bundle(
        tmp_path,
        name="search_test",
        split="search",
        visible=True,
        seeds=[11, 22],
    )
    validation = _seed_bundle(
        tmp_path,
        name="validation_test",
        split="validation",
        visible=True,
        seeds=[33, 44],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_test",
        split="promotion",
        visible=False,
        seeds=[999_991, 999_992],
    )
    raw = {
        "name": f"discovery_{family}_test",
        "schema_version": 1,
        "artifact_root": "artifacts/discovery",
        "target": {
            "scenario": "baseline_structure",
            "experiment": "configs/experiments/baseline_experiment.yaml",
            "primary_metric": "mean_total_cost",
        },
        "candidate": {
            "family": family,
            "representations": representations or ["direct_policy"],
            "action_shape": "(B, 37)",
            "allowed_imports": ["torch"],
            "mutation_scope": mutation_scope or ["candidate_policy", "candidate_config"],
        },
        "seeds": {
            "search": str(search),
            "validation": str(validation),
            "promotion": str(promotion),
            "common_random_numbers": True,
        },
        "gates": [
            {
                "name": "static_scan",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 5,
                    "memory_bytes": -1,
                    "device": "cpu",
                },
            },
            {
                "name": "tiny_invariant_rollout",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 20,
                    "memory_bytes": -1,
                    "device": "cpu",
                    "num_envs": 2,
                    "episode_horizon": 2,
                },
            },
        ],
    }
    if family == "trainable_policy":
        raw["candidate"]["policy_search_representations"] = representations or [
            "centralized_mlp"
        ]
        raw["candidate"]["implementation_mechanisms"] = ["trainable_module"]
        raw["candidate"]["action_formats"] = ["raw_representation"]
        raw["trainable"] = {
            "enabled": True,
            "default_stage": "trainable_smoke",
            "stages": {
                "trainable_smoke": {
                    "evidence_tier": "smoke",
                    "purpose": "trainable interface smoke",
                    "gate_name": "tiny_invariant_rollout",
                    "ranking_eligible": False,
                    "candidate_context_role": "trainable_smoke_wiring_evidence",
                    "min_total_steps": 1,
                    "checkpoint_selection_metric": "latest_env_steps",
                }
            },
        }
    elif set(representations or []).intersection({"smoke_template", "action_scale_probe"}):
        raw["candidate"]["policy_search_representations"] = representations or [
            "action_scale_probe"
        ]
        raw["candidate"]["implementation_mechanisms"] = ["action_scale_probe"]
        raw["candidate"]["action_formats"] = ["raw_representation"]
    return _write_yaml(tmp_path / f"discovery_{family}.yaml", raw)


def _candidate_file(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "candidate.py"
    path.write_text(body, encoding="utf-8")
    return path


def _default_mdp_declaration() -> dict:
    return {
        "state_variables": {"reads": ["observation"], "changes": []},
        "decision_variables": {
            "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
            "changes": [],
        },
        "exogenous_information": {"reads": [], "changes": []},
        "transition_function": {"reads": "simulator outputs only", "changes": []},
        "objective_function": {
            "training_proxy": None,
            "final_metric": "mean_total_cost",
            "changes": [],
        },
    }


def _default_mutation_scope(family: str) -> list[str]:
    if family in {"reward_shaper", "curriculum"}:
        return ["candidate_config"]
    if family == "analyzer":
        return ["analyzer"]
    return ["candidate_policy", "candidate_config"]


def _with_required_metadata(metadata: dict) -> dict:
    family = metadata.get("family", "direct_policy")
    required = {
        "mdp_declaration": _default_mdp_declaration(),
        "allowed_imports": ["torch"],
        "mutation_scope": _default_mutation_scope(family),
        "device": "cpu",
        "budgets": {"timeout_sec": 20, "memory_bytes": -1, "device": "cpu"},
    }
    return {**required, **metadata}


def _zero_candidate_with_metadata(tmp_path: Path, metadata: dict) -> Path:
    metadata = _with_required_metadata(metadata)
    return _candidate_file(
        tmp_path,
        f"""
import torch

CANDIDATE_METADATA = {metadata!r}


class CandidatePolicy:
    family = CANDIDATE_METADATA["family"]

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )


def test_raw_action_scale_probe_candidate_decodes_before_evaluation(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        family="policy_representation",
        representations=["action_scale_probe"],
    )
    metadata = _with_required_metadata(
        {
            "family": "policy_representation",
            "representation": "action_scale_probe",
            "policy_search_representation": "action_scale_probe",
            "implementation_mechanism": "action_scale_probe",
            "action_format": "raw_representation",
            "hypothesis": "raw smoke logits are evaluator-decoded to simulator actions",
        }
    )
    candidate = _candidate_file(
        tmp_path,
        f"""
import torch

CANDIDATE_METADATA = {metadata!r}


class CandidatePolicy:
    family = "policy_representation"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.full(
            (observation.shape[0], context.action_dim),
            -1.0,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_evaluate(config, candidate=str(candidate), output=tmp_path / "raw_mlp")

    assert result.score.status == "passed"
    assert result.candidate_record.policy_search_representation == "action_scale_probe"


def test_trainable_candidate_without_training_contract_fails_closed(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        family="trainable_policy",
        representations=["centralized_mlp"],
        mutation_scope=["candidate_policy", "candidate_config", "training_config"],
    )
    metadata = {
        "family": "trainable_policy",
        "representation": "centralized_mlp",
        "policy_search_representation": "centralized_mlp",
        "hypothesis": "trainable candidate lacks required checkpoint-backed contract",
        "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
        "training_config": {
            "algorithm": "ppo",
            "device": "cpu",
            "single_rank": True,
        },
    }
    candidate = _zero_candidate_with_metadata(tmp_path, metadata)

    result = run_discover_evaluate(config, candidate=str(candidate), output=tmp_path / "trainable")

    assert result.score.status == "failed"
    assert result.score.failure_category == "invalid_interface"
    assert "implementation_mechanism" in (result.score.failure_reason or "")


@pytest.mark.parametrize(
    ("exc", "category"),
    [
        (RuntimeError("loss is nan"), "nan_or_inf"),
        (TimeoutError("training timed out"), "timeout"),
        (MemoryError("allocator out of memory"), "memory_budget_exceeded"),
    ],
)
def test_trainable_failure_mapping(exc: BaseException, category: str) -> None:
    assert map_training_failure(exc) == category


def test_reward_shaper_cannot_override_final_evaluation(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        family="reward_shaper",
        representations=["reward_shaper"],
        mutation_scope=["candidate_config"],
    )
    metadata = {
        "family": "reward_shaper",
        "representation": "reward_shaper",
        "hypothesis": "invalid shaper tries to rank on shaped reward",
        "final_metric": "shaped_reward",
    }
    candidate = _zero_candidate_with_metadata(tmp_path, metadata)

    result = run_discover_evaluate(config, candidate=str(candidate), output=tmp_path / "reward")

    assert result.score.status == "failed"
    assert result.score.failure_category == "semantic_drift"
    assert "cannot set final_metric" in (result.score.failure_reason or "")


def test_curriculum_cannot_define_target_evaluation(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        family="curriculum",
        representations=["curriculum"],
        mutation_scope=["candidate_config"],
    )
    metadata = {
        "family": "curriculum",
        "representation": "curriculum",
        "hypothesis": "invalid curriculum tries to choose target evaluation",
        "target_evaluation": {"scenario": "easy_mode"},
    }
    candidate = _zero_candidate_with_metadata(tmp_path, metadata)

    result = run_discover_evaluate(config, candidate=str(candidate), output=tmp_path / "curriculum")

    assert result.score.status == "failed"
    assert result.score.failure_category == "semantic_drift"
    assert "cannot define target evaluation" in (result.score.failure_reason or "")


def test_analyzer_cannot_mutate_logged_simulator_outputs(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        family="analyzer",
        representations=["analyzer"],
        mutation_scope=["analyzer"],
    )
    metadata = {
        "family": "analyzer",
        "representation": "analyzer",
        "hypothesis": "invalid analyzer tries to mutate simulator logs",
        "mutation_scope": ["analyzer"],
        "mutates_simulator_outputs": True,
    }
    candidate = _zero_candidate_with_metadata(tmp_path, metadata)

    result = run_discover_evaluate(config, candidate=str(candidate), output=tmp_path / "analyzer")

    assert result.score.status == "failed"
    assert result.score.failure_category == "forbidden_side_effect"
    assert "mutation of logged outputs" in (result.score.failure_reason or "")


def test_mdp_changes_are_rejected_as_modeling_proposals(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    metadata = {
        "family": "direct_policy",
        "representation": "direct_policy",
        "hypothesis": "invalid candidate tries to change transition semantics",
        "mdp_declaration": {
            "state_variables": {"reads": ["observation"], "changes": []},
            "decision_variables": {"reads": [], "changes": []},
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": "simulator outputs only", "changes": ["rationing"]},
            "objective_function": {
                "training_proxy": None,
                "final_metric": "mean_total_cost",
                "changes": [],
            },
        },
    }
    candidate = _zero_candidate_with_metadata(tmp_path, metadata)

    result = run_discover_evaluate(config, candidate=str(candidate), output=tmp_path / "mdp")

    assert result.score.status == "failed"
    assert result.score.failure_category == "semantic_drift"
    assert "MDP changes" in (result.score.failure_reason or "")


def test_mlp_and_gnn_representation_decode_to_sku_level_actions() -> None:
    graph = compile_graph(BASELINE_CSV_DIR, device="cpu")
    batch_size = 3

    flat_raw = torch.full((batch_size, graph.num_actions), -2.0)
    mlp_actions = decode_candidate_action(
        flat_raw,
        graph,
        representation="centralized_mlp",
        action_format="raw_representation",
        method=NonNegativityMethod.CLAMP,
        scale=1.0,
        round_to_int=False,
    )
    assert mlp_actions.shape == (batch_size, graph.num_actions)
    assert torch.count_nonzero(mlp_actions) == 0

    dense_raw = torch.full((batch_size, graph.num_edges, graph.num_skus), -1.0)
    dense_raw[:, graph.action_edge, graph.action_sku] = 2.0
    gnn_actions = decode_candidate_action(
        dense_raw,
        graph,
        representation="gnn_policy",
        action_format="raw_representation",
        method=NonNegativityMethod.CLAMP,
        scale=1.0,
        round_to_int=False,
    )
    assert gnn_actions.shape == (batch_size, graph.num_actions)
    assert torch.all(gnn_actions == 2.0)


def test_action_decode_settings_follow_resolved_experiment_config() -> None:
    experiment = load_experiment(REPO_ROOT / "configs" / "experiments" / "baseline_experiment.yaml")
    action_config = experiment.training.action.model_copy(
        update={"method": "clamp", "scale": 7.0, "round_to_int": False}
    )
    training_config = experiment.training.model_copy(update={"action": action_config})
    experiment = experiment.model_copy(update={"training": training_config})

    settings = _action_decode_settings(experiment)

    assert settings.method == NonNegativityMethod.CLAMP
    assert settings.scale == 7.0
    assert settings.round_to_int is False


def test_candidate_rollout_adapter_uses_configured_action_decode(tmp_path: Path) -> None:
    graph = compile_graph(BASELINE_CSV_DIR, device="cpu")
    obs_config = ObservationConfig(episode_length=2)
    batch_size = 2
    context = CandidateContext(
        scenario="baseline_structure",
        seed_split="search",
        device="cpu",
        batch_size=batch_size,
        observation_dim=compute_obs_dim(graph, obs_config),
        action_dim=graph.num_actions,
        num_nodes=graph.num_nodes,
        num_skus=graph.num_skus,
        num_retailers=int(graph.retailer_mask.sum().item()),
        episode_horizon=2,
        artifact_dir=tmp_path,
        primary_action_idx=torch.empty(0, 0, 0, dtype=torch.long),
        max_ship=torch.empty(graph.num_actions),
        ss_s=torch.empty(0, 0),
        ss_S=torch.empty(0, 0),
    )

    class RawZeroCandidate:
        def reset(self, *, batch_size: int, device: str) -> None:
            pass

        def act(self, observation: torch.Tensor, context: CandidateContext) -> torch.Tensor:
            return torch.zeros(
                observation.shape[0],
                context.action_dim,
                dtype=torch.float32,
                device=observation.device,
            )

    adapter = CandidateRolloutAdapter(
        candidate=RawZeroCandidate(),
        context=context,
        graph=graph,
        artifact_dir=tmp_path,
        obs_config=obs_config,
        representation="centralized_mlp",
        action_format="raw_representation",
        action_method=NonNegativityMethod.CLAMP,
        action_scale=7.0,
        action_round_to_int=True,
    )
    state = SimState.zeros(batch_size, graph, L_max=1, device="cpu")

    decoded = adapter(state)

    assert torch.count_nonzero(decoded) == 0


def test_trainable_candidates_are_single_rank_without_explicit_approval(
    tmp_path: Path,
) -> None:
    config = _discovery_config(
        tmp_path,
        family="trainable_policy",
        representations=["centralized_mlp"],
        mutation_scope=["candidate_policy", "candidate_config", "training_config"],
    )
    metadata = {
        "family": "trainable_policy",
        "representation": "centralized_mlp",
        "policy_search_representation": "centralized_mlp",
        "hypothesis": "invalid trainable candidate requests distributed training",
        "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
        "training_config": {"algorithm": "ppo"},
        "num_training_ranks": 2,
    }
    candidate = _zero_candidate_with_metadata(tmp_path, metadata)

    result = run_discover_evaluate(config, candidate=str(candidate), output=tmp_path / "ddp")

    assert result.score.status == "failed"
    assert result.score.failure_category == "invalid_interface"
    assert "implementation_mechanism" in (result.score.failure_reason or "")
