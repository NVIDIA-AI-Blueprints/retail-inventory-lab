"""Discovery hard-review gate tests."""

from __future__ import annotations

import json
from pathlib import Path

from inventory_lab.config.discovery import DiscoveryCandidateConfig
from inventory_lab.discovery.evaluator import run_discover_evaluate
from inventory_lab.discovery.review import run_discover_review
from inventory_lab.discovery.selector import EvidenceBackedSelector
from inventory_lab.discovery.static_scan import scan_candidate_file
from inventory_lab.discovery.task_packets import write_task_packet_for_selector_decision
from tests.regression.test_discovery_evaluator import (
    _candidate_file,
    _default_candidate_metadata,
    _discovery_config,
    _zero_candidate,
)
from tests.regression.test_discovery_task_packets import (
    NOW,
    _idea,
    _write_baseline_pack,
)


def test_discover_review_accepts_candidate_without_simulation(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _zero_candidate(tmp_path)

    result = run_discover_review(
        config,
        candidate=str(candidate),
        output=tmp_path / "review_run",
    )

    assert result.review_record.review_status == "accepted"
    assert result.review_record.task_packet_id == "legacy_direct_evaluate"
    assert result.review_record.candidate_metadata_complete is True
    assert result.review_record.no_simulator_semantic_changes is True
    assert result.review_record.no_evaluator_loopholes is True
    assert result.review_record.no_hidden_seed_access is True
    assert result.review_record.no_hidden_cpu_sync is True
    assert result.review_path.exists()
    assert not (result.run_dir / "score.json").exists()


def test_discover_review_links_workbench_candidate_to_task_packet(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    workbench_dir = tmp_path / "workbench"
    baseline_path = _write_baseline_pack(workbench_dir)
    ideas, decision = _single_policy_idea_selection()
    bundle = write_task_packet_for_selector_decision(
        config,
        run_dir=workbench_dir,
        ideas=ideas,
        selector_decision=decision,
        baseline_pack_path=baseline_path,
        created_at=NOW,
    )
    candidate_dir = workbench_dir / "candidates" / bundle.task_packet.task_packet_id
    candidate_dir.mkdir(parents=True)
    metadata = _default_candidate_metadata()
    metadata.update(
        {
            "task_packet_id": bundle.task_packet.task_packet_id,
            "idea_ids": list(bundle.task_packet.idea_ids),
            "selector_decision_id": bundle.task_packet.selector_decision_id,
            "artifact_output_dir": bundle.task_packet.artifact_output_dir,
        }
    )
    candidate = _candidate_file(candidate_dir, _zero_candidate_body(), metadata=metadata)

    result = run_discover_review(
        config,
        candidate=str(candidate),
        output=tmp_path / "workbench_review",
    )

    assert result.review_record.review_status == "accepted"
    assert result.review_record.task_packet_id == bundle.task_packet.task_packet_id
    assert result.review_record.check_results["task_packet_provenance"]["status"] == "passed"
    assert result.review_record.reviewed_artifact_paths["task_packet"] == str(
        bundle.task_packet_path
    )


def test_discover_review_rejects_task_packet_provenance_mismatch(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    workbench_dir = tmp_path / "workbench"
    baseline_path = _write_baseline_pack(workbench_dir)
    ideas, decision = _single_policy_idea_selection()
    bundle = write_task_packet_for_selector_decision(
        config,
        run_dir=workbench_dir,
        ideas=ideas,
        selector_decision=decision,
        baseline_pack_path=baseline_path,
        created_at=NOW,
    )
    candidate_dir = workbench_dir / "candidates" / bundle.task_packet.task_packet_id
    candidate_dir.mkdir(parents=True)
    metadata = _default_candidate_metadata()
    metadata.update(
        {
            "task_packet_id": bundle.task_packet.task_packet_id,
            "idea_ids": ["different_idea"],
            "selector_decision_id": bundle.task_packet.selector_decision_id,
        }
    )
    candidate = _candidate_file(candidate_dir, _zero_candidate_body(), metadata=metadata)

    result = run_discover_review(
        config,
        candidate=str(candidate),
        output=tmp_path / "workbench_reject",
    )

    assert result.review_record.review_status == "rejected"
    assert result.review_record.failure_categories == ["unreproducible_artifact"]
    assert result.review_record.check_results["task_packet_provenance"]["status"] == "failed"
    assert result.review_record.reviewed_artifact_paths["task_packet"] == str(
        bundle.task_packet_path
    )


def test_discover_evaluate_rejects_task_packet_provenance_before_simulation(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    workbench_dir = tmp_path / "workbench"
    baseline_path = _write_baseline_pack(workbench_dir)
    ideas, decision = _single_policy_idea_selection()
    bundle = write_task_packet_for_selector_decision(
        config,
        run_dir=workbench_dir,
        ideas=ideas,
        selector_decision=decision,
        baseline_pack_path=baseline_path,
        created_at=NOW,
    )
    candidate_dir = workbench_dir / "candidates" / bundle.task_packet.task_packet_id
    candidate_dir.mkdir(parents=True)
    metadata = _default_candidate_metadata()
    metadata.update(
        {
            "task_packet_id": bundle.task_packet.task_packet_id,
            "idea_ids": ["different_idea"],
            "selector_decision_id": bundle.task_packet.selector_decision_id,
        }
    )
    candidate = _candidate_file(candidate_dir, _zero_candidate_body(), metadata=metadata)

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "eval_workbench_reject",
    )

    review_path = Path(result.score.artifacts["review_record"])
    review_payload = json.loads(review_path.read_text(encoding="utf-8"))
    assert result.score.status == "failed"
    assert result.score.failure_category == "unreproducible_artifact"
    assert result.score.gates[-1].name == "hard_review"
    assert review_payload["check_results"]["task_packet_provenance"]["status"] == "failed"
    assert review_payload["reviewed_artifact_paths"]["task_packet"] == str(bundle.task_packet_path)
    assert "candidate_summary" not in result.score.artifacts
    assert "baseline_summary" not in result.score.artifacts


def test_discover_review_rejects_static_host_sync_risk(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        if observation.sum() > 0:
            return torch.ones(
                observation.shape[0],
                context.action_dim,
                dtype=torch.float32,
                device=observation.device,
            )
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_review(config, candidate=str(candidate), output=tmp_path / "reject")

    assert result.review_record.review_status == "rejected"
    assert result.review_record.failure_categories == ["static_check_failed"]
    assert result.review_record.no_hidden_cpu_sync is True
    assert result.review_record.check_results["static_scan"]["status"] == "failed"


def test_discover_review_rejects_hidden_seed_without_leaking_id(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch

# Forbidden candidate-visible hidden promotion seed: 999991


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_review(
        config,
        candidate=str(candidate),
        output=tmp_path / "hidden_seed_review",
    )

    payload = result.review_path.read_text(encoding="utf-8")
    assert result.review_record.review_status == "rejected"
    assert result.review_record.failure_categories == ["hidden_seed_access"]
    assert result.review_record.no_hidden_seed_access is False
    assert "999991" not in payload


def test_discover_evaluate_writes_rejected_review_before_simulation(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim + 1,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_evaluate(config, candidate=str(candidate), output=tmp_path / "eval")

    review_path = Path(result.score.artifacts["review_record"])
    review_payload = json.loads(review_path.read_text(encoding="utf-8"))
    assert result.score.status == "failed"
    assert result.score.failure_category == "shape_or_device_mismatch"
    assert result.score.gates[-1].name == "hard_review"
    assert review_payload["review_status"] == "rejected"
    assert review_payload["failure_categories"] == ["shape_or_device_mismatch"]
    assert "candidate_summary" not in result.score.artifacts
    assert "baseline_summary" not in result.score.artifacts


def test_discover_evaluate_legacy_review_compatibility_skips_review_gate(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    candidate = _zero_candidate(tmp_path)

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "legacy",
        legacy_review_compatibility=True,
    )

    assert result.score.status == "passed"
    assert "review_record" not in result.score.artifacts
    assert "hard_review" not in [gate.name for gate in result.score.gates]


def test_static_scan_rejects_tensor_truthiness_and_simulator_imports(
    tmp_path: Path,
) -> None:
    truthy_dir = tmp_path / "truthy"
    sim_import_dir = tmp_path / "sim_import"
    truthy_dir.mkdir()
    sim_import_dir.mkdir()
    truthy_candidate = _candidate_file(
        truthy_dir,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        if observation:
            return torch.ones(
                observation.shape[0],
                context.action_dim,
                dtype=torch.float32,
                device=observation.device,
            )
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )
    sim_import_candidate = _candidate_file(
        sim_import_dir,
        """
from inventory_lab.sim.transition import step

import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        del step
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["direct_policy"],
        action_shape="(B, 37)",
        allowed_imports=["torch", "inventory_lab.sim.transition"],
        mutation_scope=["candidate_policy"],
    )

    truthy_result = scan_candidate_file(truthy_candidate, candidate_config)
    sim_import_result = scan_candidate_file(sim_import_candidate, candidate_config)

    assert not truthy_result.passed
    assert truthy_result.findings[0].category == "static_check_failed"
    assert not sim_import_result.passed
    assert sim_import_result.findings[0].category == "semantic_drift"


def test_static_scan_allows_optional_tensor_guards_and_metadata_checks(
    tmp_path: Path,
) -> None:
    safe_dir = tmp_path / "safe"
    risky_dir = tmp_path / "risky"
    risky_membership_dir = tmp_path / "risky_membership"
    safe_dir.mkdir()
    risky_dir.mkdir()
    risky_membership_dir.mkdir()
    safe_candidate = _candidate_file(
        safe_dir,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        features = observation
        if features is None:
            return torch.zeros(
                1,
                context.action_dim,
                dtype=torch.float32,
                device=observation.device,
            )
        if features is not None and features.dim() >= 2:
            width = features.shape[1]
        else:
            width = context.action_dim
        if not features.is_floating_point():
            features = features.to(torch.float32)
        if features.shape[0] > 0 and features.numel() >= width:
            return torch.zeros(
                features.shape[0],
                context.action_dim,
                dtype=torch.float32,
                device=features.device,
            )
        return torch.zeros(
            features.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=features.device,
        )
""",
    )
    risky_candidate = _candidate_file(
        risky_dir,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        if observation.sum() > 0:
            return torch.ones(
                observation.shape[0],
                context.action_dim,
                dtype=torch.float32,
                device=observation.device,
            )
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )
    risky_membership_candidate = _candidate_file(
        risky_membership_dir,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        candidates = [observation]
        if observation in candidates:
            return torch.ones(
                observation.shape[0],
                context.action_dim,
                dtype=torch.float32,
                device=observation.device,
            )
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["direct_policy"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    safe_result = scan_candidate_file(safe_candidate, candidate_config)
    risky_result = scan_candidate_file(risky_candidate, candidate_config)
    risky_membership_result = scan_candidate_file(risky_membership_candidate, candidate_config)

    assert safe_result.passed, safe_result.failure_reason()
    assert not risky_result.passed
    assert risky_result.findings[0].category == "static_check_failed"
    assert not risky_membership_result.passed
    assert risky_membership_result.findings[0].category == "static_check_failed"


def test_static_scan_rejects_observation_object_field_lookup(tmp_path: Path) -> None:
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        value = None
        for name in ("features", "t"):
            if hasattr(observation, name):
                value = getattr(observation, name)
        if value is None:
            value = observation
        return torch.zeros(
            value.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=value.device,
        )
""",
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["direct_policy"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert not result.passed
    assert {finding.category for finding in result.findings} == {"invalid_interface"}
    assert "flat torch.Tensor" in result.failure_reason()


def test_static_scan_rejects_neural_label_on_constant_template(tmp_path: Path) -> None:
    metadata = _default_candidate_metadata()
    metadata.update(
        {
            "representation": "centralized_mlp",
            "policy_search_representation": "centralized_mlp",
            "implementation_mechanism": "trainable_module",
            "action_format": "raw_representation",
            "uses_observation": True,
            "action_decoder": "flat_edge_sku_raw",
            "feature_contract": {
                "observation_scope": "global",
                "action_decoder": "flat_edge_sku_raw",
            },
        }
    )
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.full(
            (observation.shape[0], context.action_dim),
            0.0,
            dtype=torch.float32,
            device=observation.device,
        )
""",
        metadata=metadata,
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["centralized_mlp"],
        policy_search_representations=["centralized_mlp"],
        implementation_mechanisms=["trainable_module"],
        action_formats=["raw_representation"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert not result.passed
    assert {finding.category for finding in result.findings} == {
        "invalid_interface",
        "semantic_drift",
        "static_check_failed",
    }
    assert "observation data" in result.failure_reason()
    assert "torch.nn.Module" in result.failure_reason()
    assert "constant-zero behavior" in result.failure_reason()
    assert "static tensor factory inside act()" in result.failure_reason()


def test_static_scan_allows_explicit_action_scale_probe_template(tmp_path: Path) -> None:
    metadata = _default_candidate_metadata()
    metadata.update(
        {
            "representation": "action_scale_probe",
            "policy_search_representation": "action_scale_probe",
            "implementation_mechanism": "action_scale_probe",
            "action_format": "raw_representation",
        }
    )
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.full(
            (observation.shape[0], context.action_dim),
            -0.25,
            dtype=torch.float32,
            device=observation.device,
        )
""",
        metadata=metadata,
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["action_scale_probe"],
        policy_search_representations=["action_scale_probe"],
        implementation_mechanisms=["action_scale_probe"],
        action_formats=["raw_representation"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert result.passed, result.failure_reason()


def test_static_scan_accepts_metadata_and_source_for_trainable_mlp(tmp_path: Path) -> None:
    metadata = _default_candidate_metadata()
    metadata.update(
        {
            "representation": "centralized_mlp",
            "policy_search_representation": "centralized_mlp",
            "implementation_mechanism": "trainable_module",
            "action_format": "raw_representation",
            "uses_observation": True,
            "action_decoder": "flat_edge_sku_raw",
            "feature_contract": {
                "observation_scope": "global",
                "action_decoder": "flat_edge_sku_raw",
            },
        }
    )
    candidate = _candidate_file(
        tmp_path,
        """
import torch
from torch import nn


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.LazyLinear(37)

    def forward(self, observation, action_dim):
        return self.linear(observation)[:, :action_dim]


class CandidatePolicy(nn.Module):
    family = "direct_policy"

    def __init__(self):
        super().__init__()
        self.model = TinyPolicy()

    def reset(self, *, batch_size, device):
        del batch_size
        self.to(device)

    def act(self, observation, context):
        return self.model(observation, context.action_dim)
""",
        metadata=metadata,
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["centralized_mlp"],
        policy_search_representations=["centralized_mlp"],
        implementation_mechanisms=["trainable_module"],
        action_formats=["raw_representation"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert result.passed, result.failure_reason()


def _zero_candidate_body() -> str:
    return """
import torch


class CandidatePolicy:
    family = "direct_policy"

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
"""


def _single_policy_idea_selection():
    ideas = [_idea("idea_policy")]
    decision = EvidenceBackedSelector(idea_budget=1).select(
        ideas=ideas,
        input_artifact_ids=["baseline_pack_001", "ideas/index.jsonl"],
        created_at=NOW,
    )
    return ideas, decision
