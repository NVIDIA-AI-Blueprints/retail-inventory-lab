"""Prompt and coding task-packet artifact tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from inventory_lab.discovery.artifacts import (
    DiscoveryArtifactSeedLeakError,
    DiscoveryArtifactStore,
)
from inventory_lab.discovery.candidate_workspace_contract import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_METADATA_TEMPLATE_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_TASK_PACKET_PATH,
    candidate_artifact_output_dir,
    forbidden_candidate_workspace_prompt_path_references,
    missing_candidate_workspace_prompt_contract_tokens,
    task_packet_expected_outputs,
)
from inventory_lab.discovery.constants import (
    FORBIDDEN_MUTATION_SURFACES,
    RUNTIME_NEUTRAL_CODING_PROFILE,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
)
from inventory_lab.discovery.evaluator import load_discovery_config
from inventory_lab.discovery.ideas import create_idea_record, write_idea_records
from inventory_lab.discovery.models import (
    BaselineComparison,
    BaselineEvidencePack,
    CodingTaskPacket,
    GateResult,
    IdeaRecord,
    SelectorDecision,
)
from inventory_lab.discovery.selector import EvidenceBackedSelector, write_selector_decision
from inventory_lab.discovery.task_packets import (
    TaskPacketBoundaryError,
    write_task_packet_for_selector_decision,
)
from inventory_lab.run import run_discover_plan_candidates
from tests.regression.deep_agents_fixtures import MockAgentExecutor

NOW = "2026-05-06T00:00:00+00:00"


def test_task_packet_artifacts_are_reproducible_and_complete(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "promotion_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, decision = _write_ideas_and_selector(run_dir)

    first = write_task_packet_for_selector_decision(
        config,
        run_dir=run_dir,
        ideas=ideas,
        selector_decision=decision,
        baseline_pack_path=baseline_path,
        created_at=NOW,
    )
    second = write_task_packet_for_selector_decision(
        config,
        run_dir=run_dir,
        ideas=ideas,
        selector_decision=decision,
        baseline_pack_path=baseline_path,
        created_at=NOW,
    )

    packet = DiscoveryArtifactStore(run_dir).read_json(
        f"task_packets/{first.task_packet.task_packet_id}.json",
        CodingTaskPacket,
    )
    prompt_metadata = json.loads(first.prompt_metadata_path.read_text(encoding="utf-8"))
    prompt_markdown = first.prompt_path.read_text(encoding="utf-8")

    assert first.task_packet == second.task_packet
    assert first.task_packet_path == second.task_packet_path
    assert packet.task_packet_id == first.task_packet.task_packet_id
    assert packet.coding_agent_profile == RUNTIME_NEUTRAL_CODING_PROFILE
    assert packet.baseline_pack_id == "baseline_pack_001"
    assert packet.allowed_mutation_surface == ["candidate_policy", "candidate_config"]
    assert packet.candidate_api_contract["action_shape"] == "(B, 37)"
    hot_path_contract = packet.evaluation_plan["runtime_hot_path_contract"]
    assert "runtime_hot_path_contract" not in packet.candidate_api_contract
    assert hot_path_contract["contract_name"] == "runtime_gpu_hot_path"
    assert (
        hot_path_contract["budget_source"]
        == "validated DiscoveryConfig.runtime_gpu_hot_path.budget"
    )
    assert hot_path_contract["max_act_time_ratio"] == 17.5
    assert hot_path_contract["act_timing_warmup"] == 2
    assert hot_path_contract["act_timing_repeats"] == 4
    assert hot_path_contract["runtime_sync_policy"] == "cpu_diagnostic"
    assert hot_path_contract["cuda_timing_source"] == "cuda_event"
    assert hot_path_contract["cpu_runtime_category"] == "cpu_runtime_diagnostic"
    assert hot_path_contract["gpu_synchronization_evidence_required"] is True
    assert hot_path_contract["cpu_timing_is_diagnostic_only"] is True
    assert "flat 2-D torch.Tensor" in packet.candidate_api_contract["observation_contract"]
    assert "on-hand inventory" in packet.candidate_api_contract["observation_layout"]
    assert "context.action_dim" in packet.candidate_api_contract["action_width_source"]
    assert (
        "raw_representation outputs are evaluator-decoded"
        in (packet.candidate_api_contract["return_tensor"])
    )
    metadata_template = packet.candidate_metadata_template
    preflight_budget = metadata_template["preflight_budget"]
    execution_budget = metadata_template["execution_budget"]
    assert preflight_budget["gate_name"] == "static_scan"
    assert preflight_budget["gate_kind"] == "static_scan"
    assert preflight_budget["device"] == "cpu"
    assert execution_budget["gate_name"] == "runtime_gpu_hot_path"
    assert execution_budget["gate_kind"] == "runtime_gpu_hot_path"
    assert metadata_template["device"] == execution_budget["device"]
    assert metadata_template["budgets"] == {
        "timeout_sec": execution_budget["timeout_sec"],
        "memory_bytes": execution_budget["memory_bytes"],
        "device": execution_budget["device"],
    }
    assert packet.candidate_metadata_template["mdp_declaration"]["objective_function"] == {
        "training_proxy": None,
        "final_metric": "mean_total_cost",
        "changes": [],
    }
    assert packet.candidate_metadata_template["task_packet_id"] == packet.task_packet_id
    assert packet.candidate_metadata_template["idea_ids"] == packet.idea_ids
    assert packet.candidate_metadata_template["selector_decision_id"] == packet.selector_decision_id
    assert packet.candidate_metadata_template["artifact_output_dir"] == (
        candidate_artifact_output_dir(packet.task_packet_id)
    )
    assert packet.expected_outputs == task_packet_expected_outputs(packet.task_packet_id)
    assert packet.expected_outputs["candidate_file"] == CANDIDATE_MODULE_PATH
    assert packet.expected_outputs["candidate_metadata_file"] == CANDIDATE_METADATA_PATH
    assert "task_packet_id" in packet.expected_outputs["required_metadata_fields"]
    assert packet.review_gate_requirements["no_hidden_seed_access"] is True
    assert (
        packet.review_gate_requirements["side_effect_boundary"]
        == "candidate_workspace_allowlist_then_harness_copy"
    )
    assert packet.governance_constraints["no_simulator_semantic_changes"] is True
    assert packet.evaluation_plan["candidate_visible_gates"][0]["seed_split"] == "search"
    assert "999991" not in prompt_markdown
    assert f"`{CANDIDATE_MODULE_PATH}` at the candidate workspace root" in prompt_markdown
    assert f"`{CANDIDATE_METADATA_PATH}` at the candidate workspace root" in prompt_markdown
    assert f"`{CANDIDATE_TASK_PACKET_PATH}`" in prompt_markdown
    assert f"`{CANDIDATE_METADATA_TEMPLATE_PATH}`" in prompt_markdown
    assert "`expected_outputs.required_metadata_fields`" in prompt_markdown
    assert "reset(*, batch_size: int, device: str)" in prompt_markdown
    assert "act(observation, context)" in prompt_markdown
    assert "observation is a flat 2-D torch.Tensor" in prompt_markdown
    assert "context.action_dim" in prompt_markdown
    assert "torch.nn.Module-backed" in prompt_markdown
    assert "do not call static torch tensor factories inside `act()`" in prompt_markdown
    assert "`torch.arange`" in prompt_markdown
    assert "`torch.zeros`" in prompt_markdown
    assert "Forbidden direct unsafe calls" in prompt_markdown
    assert "eval()" in prompt_markdown
    assert "exec()" in prompt_markdown
    assert (
        "torch.nn.Module.eval() may be used only during setup outside rollout-facing act()"
        in prompt_markdown
    )
    assert "reusable masks, offsets, and shape buffers in `reset()`" in prompt_markdown
    assert "per-environment Python loops" in prompt_markdown
    assert "runtime_gpu_hot_path" in prompt_markdown
    assert "validated DiscoveryConfig.runtime_gpu_hot_path.budget" in prompt_markdown
    assert "max_act_time_ratio=17.5" in prompt_markdown
    assert "act_timing_warmup=2" in prompt_markdown
    assert "act_timing_repeats=4" in prompt_markdown
    assert "runtime_sync_policy=cpu_diagnostic" in prompt_markdown
    assert "CPU timing is diagnostic only" in prompt_markdown
    assert "gpu_synchronization_evidence=true" in prompt_markdown
    assert ".cursor/skills" not in prompt_markdown
    assert ".cursor/skills" not in json.dumps(packet.model_dump(mode="json"), sort_keys=True)
    assert missing_candidate_workspace_prompt_contract_tokens(prompt_markdown) == []
    assert forbidden_candidate_workspace_prompt_path_references(prompt_markdown) == []
    loaded_config = load_discovery_config(config)
    assert prompt_metadata["budget_report"]["prompt_markdown"]["max_total_chars"] == (
        loaded_config.context_budgets["prompt_markdown"].max_total_chars
    )
    assert "do not write nested candidate artifact paths" in prompt_markdown
    assert prompt_metadata["prompt_hash"] == packet.prompt_hash


def test_task_packet_rejects_selected_neural_idea_when_config_only_allows_smoke(
    tmp_path: Path,
) -> None:
    config = _smoke_only_discovery_config(tmp_path)
    run_dir = tmp_path / "representation_mismatch_run"
    idea = _idea("idea_gnn", tag="gnn_policy")
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[idea],
        input_artifact_ids=["idea_gnn"],
        created_at=NOW,
    )

    with pytest.raises(ValueError, match="selected idea representation is not allowed"):
        write_task_packet_for_selector_decision(
            config,
            run_dir=run_dir,
            ideas=[idea],
            selector_decision=decision,
            created_at=NOW,
        )


def test_task_packet_preserves_neural_representation_contract(
    tmp_path: Path,
) -> None:
    config = _mixed_neural_discovery_config(tmp_path)
    run_dir = tmp_path / "neural_contract_run"
    idea = _idea(
        "idea_gnn",
        tag="gnn_policy",
        state_features=["on-hand inventory I[n,k]", "pipeline inventory P[e,k,tau]"],
    )
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[idea],
        input_artifact_ids=["idea_gnn"],
        created_at=NOW,
    )

    bundle = write_task_packet_for_selector_decision(
        config,
        run_dir=run_dir,
        ideas=[idea],
        selector_decision=decision,
        created_at=NOW,
    )

    template = bundle.task_packet.candidate_metadata_template
    assert template["representation"] == "gnn_policy"
    assert template["policy_search_representation"] == "gnn_policy"
    assert template["implementation_mechanism"] == "agent_candidate"
    assert template["action_format"] == "raw_representation"
    assert template["uses_observation"] is True
    assert template["action_decoder"] == "evaluator_owned_nonnegativity_decode"
    assert template["feature_contract"]["message_passing"] is True
    neural_contract = bundle.task_packet.candidate_api_contract[
        TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD
    ]
    assert neural_contract["candidate_policy_class"] == "CandidatePolicy"
    assert neural_contract["action_width_source"] == "context.action_dim"
    assert neural_contract["output_shape"] == "(B, |F|)"
    assert neural_contract["evaluator_owned_action_decoding"] is True
    assert neural_contract["vectorized_device_native_act_required"] is True
    assert neural_contract["setup_outside_act_required"] is True
    assert set(neural_contract["policy_search_representations"]) == {
        "centralized_mlp",
        "decentralized_mlp",
        "gnn_policy",
    }
    assert set(neural_contract["representation_guidance"]) == {
        "centralized_mlp",
        "decentralized_mlp",
        "gnn_policy",
    }
    assert "message_passing" in neural_contract["representation_guidance"]["gnn_policy"]
    assert ".cursor/skills" not in json.dumps(neural_contract, sort_keys=True)
    prompt_markdown = bundle.prompt_path.read_text(encoding="utf-8")
    assert TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD in prompt_markdown
    assert "centralized_mlp" in prompt_markdown
    assert "decentralized_mlp" in prompt_markdown
    assert "gnn_policy" in prompt_markdown
    assert "uses observation values" in prompt_markdown
    assert "output shape (B, |F|)" in prompt_markdown
    assert "evaluator-owned action decoding" in prompt_markdown
    assert "vectorized device-native act" in prompt_markdown
    assert "setup outside rollout-facing act" in prompt_markdown
    assert "no action-scale probes" in prompt_markdown
    assert "torch.nn.Module-backed" in prompt_markdown
    assert template["mdp_declaration"]["state_variables"]["reads"] == [
        "on-hand inventory I[n,k]",
        "pipeline inventory P[e,k,tau]",
    ]


def test_plan_candidates_writes_prompt_and_task_packet(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "plan_candidates_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)

    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id for idea in ideas],
        idea_budget=2,
        candidate_budget=1,
        combine=True,
        baseline_pack=baseline_path,
        agent_executor=MockAgentExecutor(),
    )

    assert result.task_packet_bundle is not None
    assert result.task_packet_bundle.prompt_path.exists()
    assert result.task_packet_bundle.prompt_metadata_path.exists()
    assert result.task_packet_bundle.task_packet_path.exists()
    assert result.task_packet_bundle.task_packet.selector_decision_id == (
        result.selector_decision.selector_decision_id
    )
    assert result.task_packet_bundle.task_packet.ablation_plan_id is not None
    prompt_metadata = json.loads(
        result.task_packet_bundle.prompt_metadata_path.read_text(encoding="utf-8")
    )
    prompt_markdown = result.task_packet_bundle.prompt_path.read_text(encoding="utf-8")
    task_packet_json = json.loads(
        result.task_packet_bundle.task_packet_path.read_text(encoding="utf-8")
    )
    assert "context" not in prompt_metadata
    assert "idea_catalog" not in prompt_metadata
    assert "candidate_evidence" not in prompt_metadata
    assert prompt_metadata["context_pack_ref"]["context_pack_hash"] == result.context_pack_hash
    assert prompt_metadata["input_artifact_hashes"]["context/context_pack.json"] == (
        result.context_pack_hash
    )
    assert task_packet_json["context_pack_ref"]["context_pack_hash"] == result.context_pack_hash
    assert task_packet_json["input_artifact_hashes"]["context/context_pack.json"] == (
        result.context_pack_hash
    )
    assert (
        task_packet_json["context_pack_budget_report"]["context_pack"]["emitted_chars"]
        <= (task_packet_json["context_pack_budget_report"]["context_pack"]["max_total_chars"])
    )
    assert (
        prompt_metadata["budget_report"]["prompt_markdown"]["emitted_chars"]
        <= (prompt_metadata["budget_report"]["prompt_markdown"]["max_total_chars"])
    )
    assert (
        prompt_metadata["budget_report"]["prompt_metadata"]["emitted_chars"]
        <= (prompt_metadata["budget_report"]["prompt_metadata"]["max_total_chars"])
    )
    assert (
        task_packet_json["budget_report"]["task_packet"]["emitted_chars"]
        <= (task_packet_json["budget_report"]["task_packet"]["max_total_chars"])
    )
    assert (
        len(prompt_markdown)
        <= prompt_metadata["budget_report"]["prompt_markdown"]["max_total_chars"]
    )
    for contract_name, contract_ref in task_packet_json["contract_refs"].items():
        assert contract_ref["version"].endswith(".v1")
        assert len(contract_ref["hash"]) == 64
        assert contract_name in {
            "candidate_api_contract",
            "governance_constraints",
            "evaluation_plan",
        }


def test_neural_prompt_budget_covers_required_contract_and_four_ideas(
    tmp_path: Path,
) -> None:
    config = _mixed_neural_discovery_config(tmp_path)
    run_dir = tmp_path / "neural_prompt_budget_run"
    baseline_path = _write_baseline_pack(run_dir)
    store = DiscoveryArtifactStore(run_dir)
    ideas = [
        _idea(
            f"idea_neural_{index}",
            tag="neural_policy",
            mechanism=(
                "Candidate-local neural policy representation that preserves simulator, "
                "evaluator, baseline, reward, cost, KPI, rollout, graph, source, and "
                "seed semantics while changing only the policy module and config. "
                "The mechanism uses observation values, derives action width from "
                "context.action_dim, and compares TS1 search outcomes against the "
                "configured baseline evidence. "
                f"Variant index {index} keeps the proposal distinct."
            ),
            state_features=["on-hand inventory I[n,k]", "pipeline inventory P[e,k,l]"],
        )
        for index in range(4)
    ]
    write_idea_records(store, ideas, hidden_seed_ids=[999_991])
    decision = EvidenceBackedSelector(idea_budget=4).select(
        ideas=ideas,
        input_artifact_ids=["baseline_pack_001", "ideas/index.jsonl"],
        created_at=NOW,
    )
    write_selector_decision(store, decision, hidden_seed_ids=[999_991])

    bundle = write_task_packet_for_selector_decision(
        config,
        run_dir=run_dir,
        ideas=ideas,
        selector_decision=decision,
        baseline_pack_path=baseline_path,
        created_at=NOW,
    )

    loaded_config = load_discovery_config(config)
    prompt_metadata = json.loads(bundle.prompt_metadata_path.read_text(encoding="utf-8"))
    prompt_markdown = bundle.prompt_path.read_text(encoding="utf-8")
    task_packet_json = json.loads(bundle.task_packet_path.read_text(encoding="utf-8"))
    prompt_budget = prompt_metadata["budget_report"]["prompt_markdown"]
    task_packet_budget = task_packet_json["budget_report"]["task_packet"]
    assert prompt_budget["max_total_chars"] == (
        loaded_config.context_budgets["prompt_markdown"].max_total_chars
    )
    assert task_packet_budget["max_total_chars"] == (
        loaded_config.context_budgets["task_packet"].max_total_chars
    )
    assert prompt_budget["emitted_chars"] <= prompt_budget["max_total_chars"]
    assert task_packet_budget["emitted_chars"] <= task_packet_budget["max_total_chars"]
    assert len(prompt_markdown) <= prompt_budget["max_total_chars"]
    assert TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD in prompt_markdown
    assert missing_candidate_workspace_prompt_contract_tokens(prompt_markdown) == []


def test_task_packet_seed_scan_rejects_hidden_seed_in_prompt_context(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "leaking_run"
    idea = _idea("idea_leak", mechanism="accidentally references hidden seed 999991")
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[idea],
        input_artifact_ids=["idea_leak"],
        created_at=NOW,
    )

    with pytest.raises(DiscoveryArtifactSeedLeakError, match="999991"):
        write_task_packet_for_selector_decision(
            config,
            run_dir=run_dir,
            ideas=[idea],
            selector_decision=decision,
            created_at=NOW,
        )


def test_task_packet_rejects_simulator_semantic_mutation_surface(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "semantic_drift_run"
    forbidden_surface = FORBIDDEN_MUTATION_SURFACES[0]
    idea = _idea(
        "idea_modeling",
        mutation_surface=[forbidden_surface],
        mechanism="change simulator transition order",
    )
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[idea],
        input_artifact_ids=["idea_modeling"],
        created_at=NOW,
    )

    with pytest.raises(TaskPacketBoundaryError, match="disallowed mutation surface"):
        write_task_packet_for_selector_decision(
            config,
            run_dir=run_dir,
            ideas=[idea],
            selector_decision=decision,
            created_at=NOW,
        )

    disguised_forbidden = _idea(
        "idea_disguised_modeling",
        mutation_surface=["candidate_config simulator_transition"],
        mechanism="hide simulator transition change behind a candidate config label",
    )
    disguised_decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[disguised_forbidden],
        input_artifact_ids=["idea_disguised_modeling"],
        created_at=NOW,
    )

    with pytest.raises(TaskPacketBoundaryError, match="disallowed mutation surface"):
        write_task_packet_for_selector_decision(
            config,
            run_dir=run_dir,
            ideas=[disguised_forbidden],
            selector_decision=disguised_decision,
            created_at=NOW,
        )


def test_task_packet_accepts_candidate_local_nested_mutation_surfaces(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "nested_surface_run"
    idea = _idea(
        "idea_nested_policy",
        mutation_surface=[
            "candidate_policy: gnn_policy representation",
            "candidate_config.embedding_dim",
            "policy_search_representation:gnn_policy",
            "torch_module:hidden_width",
            "action_clipping_config",
            "candidate_policy representation: dynamic_threshold",
            "candidate_config hidden width/depth",
        ],
    )
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[idea],
        input_artifact_ids=["idea_nested_policy"],
        created_at=NOW,
    )

    bundle = write_task_packet_for_selector_decision(
        config,
        run_dir=run_dir,
        ideas=[idea],
        selector_decision=decision,
        created_at=NOW,
    )

    assert bundle.task_packet.idea_ids == ["idea_nested_policy"]
    assert bundle.task_packet.allowed_mutation_surface == [
        "candidate_policy",
        "candidate_config",
    ]


def test_task_packet_records_structured_allowed_mutation_surface_contract(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "structured_surface_run"
    idea = _idea(
        "idea_structured_policy",
        mutation_surface=[
            {
                "owner": "candidate_policy",
                "surface_key": "graph_aware_threshold_head",
                "description": (
                    "Candidate-local graph-aware threshold head using visible adjacency "
                    "near baseline cost and reward comparisons."
                ),
                "mdp_semantic_change": False,
            },
            {
                "owner": "candidate_config",
                "surface_key": "demand_ema_alpha",
                "description": (
                    "Candidate-local EMA of visible demand history for baseline, cost, "
                    "and reward feature context."
                ),
                "mdp_semantic_change": False,
            },
        ],
    )
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[idea],
        input_artifact_ids=["idea_structured_policy"],
        created_at=NOW,
    )

    bundle = write_task_packet_for_selector_decision(
        config,
        run_dir=run_dir,
        ideas=[idea],
        selector_decision=decision,
        created_at=NOW,
    )

    assert [entry.owner for entry in idea.mutation_surface_contract] == [
        "candidate_policy",
        "candidate_config",
    ]
    assert [
        entry.model_dump(mode="json")
        for entry in bundle.task_packet.allowed_mutation_surface_contract
    ] == [
        {
            "owner": "candidate_policy",
            "surface_key": "candidate_policy",
            "description": "Candidate-local policy implementation surface.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_config",
            "surface_key": "candidate_config",
            "description": "Candidate-local policy configuration surface.",
            "mdp_semantic_change": False,
        },
    ]


@pytest.mark.parametrize(
    "surface",
    [
        "candidate_config.demand_process",
        "candidate_config.graph_topology_schema",
        "candidate_policy.simulator_transition",
        "candidate_policy.reward_formula",
        "candidate_config.cost_weight",
        "candidate_config.kpi_scoring",
        "candidate_policy.evaluator_scoring",
    ],
)
def test_task_packet_rejects_nearby_simulator_semantic_surfaces(
    tmp_path: Path,
    surface: str,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "structured_forbidden_surface_run"
    idea = _idea("idea_forbidden_surface", mutation_surface=[surface])
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[idea],
        input_artifact_ids=["idea_forbidden_surface"],
        created_at=NOW,
    )

    with pytest.raises(TaskPacketBoundaryError, match="disallowed mutation surface"):
        write_task_packet_for_selector_decision(
            config,
            run_dir=run_dir,
            ideas=[idea],
            selector_decision=decision,
            created_at=NOW,
        )


@pytest.mark.parametrize(
    "surface",
    [
        {
            "owner": "reward",
            "surface_key": "candidate_local_policy",
            "description": "Candidate-local policy edit.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "reward_formula",
            "description": "Candidate-local policy edit.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "candidate_local_policy",
            "description": "Candidate-local policy edit with omitted MDP semantic flag.",
        },
    ],
)
def test_task_packet_rejects_structured_forbidden_or_incomplete_mutation_contract(
    tmp_path: Path,
    surface: dict[str, object],
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "structured_forbidden_contract_run"
    valid_idea = _idea("idea_forbidden_contract")
    malformed_idea = valid_idea.model_copy(
        update={"mutation_surface": [surface], "mutation_surface_contract": []}
    )
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=[valid_idea],
        input_artifact_ids=["idea_forbidden_contract"],
        created_at=NOW,
    )

    with pytest.raises(TaskPacketBoundaryError, match="disallowed mutation surface"):
        write_task_packet_for_selector_decision(
            config,
            run_dir=run_dir,
            ideas=[malformed_idea],
            selector_decision=decision,
            created_at=NOW,
        )


def _idea(
    idea_id: str,
    *,
    mutation_surface: list[object] | None = None,
    mechanism: str | None = None,
    tag: str = "direct_policy",
    state_features: list[str] | None = None,
) -> IdeaRecord:
    return create_idea_record(
        idea_id=idea_id,
        created_at=NOW,
        source="baseline_pack_001",
        mechanism=mechanism or f"{idea_id} candidate-local policy mechanism",
        expected_kpi_impact={"mean_total_cost": "decrease"},
        novelty_diversity_tag=tag,
        risk="low",
        mutation_surface=mutation_surface or ["candidate_policy"],
        prior_evidence_artifact_ids=["baseline_pack_001"],
        evaluation_cost_estimate={"gate": "search"},
        ablation_requirements=["single_idea"],
        mdp_grounding={
            "state_features": state_features or ["on-hand inventory I[n,k]"],
            "action_mapping": "emit edge-SKU shipment requests over F",
            "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
            "evaluation_plan": ["compare against configured sS baseline"],
        },
    )


def _write_ideas_and_selector(run_dir: Path) -> tuple[list[IdeaRecord], SelectorDecision]:
    store = DiscoveryArtifactStore(run_dir)
    ideas = [
        _idea("idea_policy"),
        _idea("idea_config", mutation_surface=["candidate_config"]),
    ]
    write_idea_records(store, ideas, hidden_seed_ids=[999_991])
    decision = EvidenceBackedSelector(idea_budget=2).select(
        ideas=ideas,
        input_artifact_ids=["baseline_pack_001", "ideas/index.jsonl"],
        created_at=NOW,
    )
    write_selector_decision(store, decision, hidden_seed_ids=[999_991])
    return ideas, decision


def _write_baseline_pack(run_dir: Path) -> Path:
    pack = BaselineEvidencePack(
        baseline_pack_id="baseline_pack_001",
        created_at=NOW,
        objective={"primary_metric": "mean_total_cost", "direction": "minimize"},
        constraints={"mutation_surface": ["candidate_policy", "candidate_config"]},
        scenario="baseline_structure",
        scenario_config_snapshot_path="baseline/resolved_config.json",
        baseline_policy_ref="configs/policies/ss_policy.yaml",
        baseline_policy_kind="sS",
        allowed_mutation_surface=["candidate_policy", "candidate_config"],
        evaluation_budget={"gate": "baseline_smoke", "seed_split": "search"},
        seed_split_summaries={
            "search": {"candidate_visible": True, "seed_count": 1},
            "validation": {"candidate_visible": True, "seed_count": 1},
            "promotion": {"candidate_visible": False, "seed_count": 2},
        },
        metrics={"mean_total_cost": 10.0, "fill_rate": 1.0},
        component_kpis={"fill_rate": 1.0},
        baseline_comparisons=[
            BaselineComparison(
                baseline_id="ss_policy",
                delta_mean_total_cost=0.0,
                percent_delta_mean_total_cost=0.0,
                common_random_numbers=True,
            )
        ],
        gate_results=[
            GateResult(
                name="baseline_smoke",
                runtime_sec=0.1,
                peak_memory_bytes=0,
                status="passed",
            )
        ],
        hardware={"device": "cpu"},
        commands=[{"name": "discover-baseline"}],
        artifact_paths={"score": "baseline/score.json"},
        baseline_policy_hash="hash-baseline",
        resolved_config_hash="hash-config",
        score_hash="hash-score",
        pack_hash="hash-pack",
    )
    store = DiscoveryArtifactStore(run_dir)
    return store.write_json(
        "baseline/baseline_evidence_pack.json",
        pack,
        hidden_seed_ids=[999_991],
        scan_for_seed_leaks=True,
    )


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
            "num_envs": 1,
            "episode_horizon": 1,
        },
    )


def _discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(
        tmp_path,
        name="search_test",
        split="search",
        visible=True,
        seeds=[11],
    )
    validation = _seed_bundle(
        tmp_path,
        name="validation_test",
        split="validation",
        visible=True,
        seeds=[33],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_test",
        split="promotion",
        visible=False,
        seeds=[999_991, 999_992],
    )
    return _write_yaml(
        tmp_path / "discovery_promotion.yaml",
        {
            "name": "discovery_promotion_test",
            "schema_version": 1,
            "artifact_root": "artifacts/discovery",
            "target": {
                "scenario": "baseline_structure",
                "experiment": "configs/experiments/baseline_experiment.yaml",
                "primary_metric": "mean_total_cost",
            },
            "candidate": {
                "family": "direct_policy",
                "representations": ["direct_policy"],
                "action_shape": "(B, 37)",
                "allowed_imports": ["torch"],
                "mutation_scope": ["candidate_policy", "candidate_config"],
            },
            "seeds": {
                "search": str(search),
                "validation": str(validation),
                "promotion": str(promotion),
                "common_random_numbers": True,
            },
            "workflow": {"target_nn_candidates": 5},
            "gates": [
                {
                    "name": "static_scan",
                    "kind": "static_scan",
                    "seed_split": "search",
                    "budget": {
                        "timeout_sec": 5,
                        "memory_bytes": -1,
                        "device": "cpu",
                    },
                },
                {
                    "name": "runtime_gpu_hot_path",
                    "kind": "runtime_gpu_hot_path",
                    "seed_split": "search",
                    "budget": {
                        "timeout_sec": 12,
                        "memory_bytes": -1,
                        "device": "cpu",
                        "num_envs": 2,
                        "episode_horizon": 1,
                        "act_timing_warmup": 2,
                        "act_timing_repeats": 4,
                        "max_act_time_ratio": 17.5,
                        "runtime_sync_policy": "cpu_diagnostic",
                    },
                },
                {
                    "name": "held_out_promotion",
                    "kind": "held_out_promotion",
                    "seed_split": "promotion",
                    "budget": {
                        "timeout_sec": 20,
                        "memory_bytes": -1,
                        "device": "cpu",
                    },
                },
            ],
        },
    )


def _smoke_only_discovery_config(tmp_path: Path) -> Path:
    path = _discovery_config(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["candidate"].update(
        {
            "family": "policy_representation",
            "representations": ["action_scale_probe"],
            "policy_search_representations": ["action_scale_probe"],
            "implementation_mechanisms": ["action_scale_probe"],
            "action_formats": ["raw_representation"],
        }
    )
    return _write_yaml(tmp_path / "discovery_smoke_only.yaml", raw)


def _mixed_neural_discovery_config(tmp_path: Path) -> Path:
    path = _discovery_config(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["candidate"].update(
        {
            "family": "policy_representation",
            "representations": ["action_scale_probe", "gnn_policy"],
            "policy_search_representations": ["action_scale_probe", "gnn_policy"],
            "implementation_mechanisms": ["action_scale_probe", "agent_candidate"],
            "action_formats": ["simulator_action", "raw_representation"],
        }
    )
    return _write_yaml(tmp_path / "discovery_mixed_neural.yaml", raw)
