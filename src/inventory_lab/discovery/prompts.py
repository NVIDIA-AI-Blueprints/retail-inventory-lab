"""Seed-redacted coding prompt artifacts for discovery.

Prompt artifacts are candidate-visible orchestration records. They summarize
existing discovery evidence and constraints, but they do not define simulator
transition, feasibility, cost, reward, KPI, graph, demand, lead-time, or
ranking semantics.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import DiscoveryConfig, DiscoveryContextBudgetConfig

from .artifacts import DiscoveryArtifactSeedLeakError, DiscoveryArtifactStore
from .candidate_workspace_contract import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_METADATA_TEMPLATE_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_NOTES_PATH,
    CANDIDATE_TASK_PACKET_PATH,
)
from .constants import (
    RUNTIME_HOT_PATH_BUDGET_SOURCE,
    RUNTIME_HOT_PATH_CONTRACT_FIELD,
    RUNTIME_HOT_PATH_GATE_KIND,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_SOURCE,
    TS1_NEURAL_POLICY_REPRESENTATIONS,
    candidate_forbidden_calls,
    forbidden_mutation_surfaces,
)
from .models import (
    BaselineEvidencePack,
    CandidateGateBudget,
    DiscoveryContextBudgetReport,
    IdeaRecord,
    RuntimeHotPathContract,
    SelectorDecision,
    Ts1NeuralImplementationContract,
)
from .representations import (
    NEURAL_IMPLEMENTATION_MECHANISMS,
    NEURAL_POLICY_REPRESENTATIONS,
    SMOKE_IMPLEMENTATION_MECHANISMS,
    SMOKE_ONLY_REPRESENTATIONS,
)
from .reproducibility import gate_action_shape, gate_target
from .seed_visibility import find_seed_id_leaks


@dataclass(frozen=True)
class CodingPromptArtifact:
    """In-memory prompt artifact before persistence."""

    prompt_id: str
    markdown: str
    metadata: dict[str, Any]
    prompt_hash: str


_DEFAULT_PROMPT_MARKDOWN_BUDGET = DiscoveryContextBudgetConfig(
    max_items=16,
    max_chars_per_item=1500,
    max_total_chars=16000,
    max_bytes=48 * 1024,
)
_DEFAULT_PROMPT_METADATA_BUDGET = DiscoveryContextBudgetConfig(
    max_items=16,
    max_chars_per_item=1200,
    max_total_chars=8000,
    max_bytes=48 * 1024,
)


def build_coding_prompt_artifact(
    discovery_config: DiscoveryConfig,
    *,
    ideas: Sequence[IdeaRecord],
    selector_decision: SelectorDecision,
    baseline_pack: BaselineEvidencePack | None,
    baseline_pack_path: Path | None,
    input_artifact_hashes: Mapping[str, str],
    context_pack_ref: Mapping[str, Any] | None = None,
    context_pack_budget_report: Mapping[str, Any] | None = None,
) -> CodingPromptArtifact:
    """Build one deterministic candidate-visible coding prompt artifact."""
    if not ideas:
        raise ValueError("at least one selected idea is required to build a prompt")

    markdown_budget = _context_budget(
        discovery_config,
        "prompt_markdown",
        _DEFAULT_PROMPT_MARKDOWN_BUDGET,
    )
    metadata_budget = _context_budget(
        discovery_config,
        "prompt_metadata",
        _DEFAULT_PROMPT_METADATA_BUDGET,
    )
    if len(ideas) > markdown_budget.max_items:
        raise ValueError(
            "selected ideas exceed prompt_markdown max_items budget: "
            f"{len(ideas)} > {markdown_budget.max_items}"
        )
    api_contract = candidate_api_contract(discovery_config)
    constraints = governance_constraints(discovery_config)
    evaluation_plan = prompt_evaluation_plan(discovery_config)
    contract_refs = prompt_contract_refs(
        candidate_api=api_contract,
        governance=constraints,
        evaluation=evaluation_plan,
    )
    selected_idea_summaries = [
        _idea_prompt_summary(idea, max_chars=markdown_budget.max_chars_per_item) for idea in ideas
    ]
    context_pack = _compact_context_pack_ref(context_pack_ref)
    context = {
        "schema_version": 1,
        "scenario": discovery_config.target.scenario,
        "primary_metric": discovery_config.target.primary_metric,
        "candidate_family": discovery_config.candidate.family,
        "representations": list(discovery_config.candidate.representations),
        "policy_search_representations": list(
            discovery_config.candidate.policy_search_representations
        ),
        "implementation_mechanisms": list(discovery_config.candidate.implementation_mechanisms),
        "action_formats": list(discovery_config.candidate.action_formats),
        "action_shape": discovery_config.candidate.action_shape,
        "allowed_imports": list(discovery_config.candidate.allowed_imports),
        "allowed_mutation_surface": list(discovery_config.candidate.mutation_scope),
        "baseline": _baseline_summary(baseline_pack, baseline_pack_path),
        "selected_ideas": selected_idea_summaries,
        "selector": _selector_prompt_summary(selector_decision),
        "candidate_api_contract": api_contract,
        "governance_constraints": constraints,
        "evaluation_plan": evaluation_plan,
        "context_pack_ref": context_pack,
        "contract_refs": contract_refs,
        "input_artifact_hashes": dict(sorted(input_artifact_hashes.items())),
    }
    markdown = render_coding_prompt(context)
    markdown_report = _budget_report_for_text(
        markdown,
        budget=markdown_budget,
        raw_source_count=len(ideas),
        included_count=len(ideas),
        omitted_count=0,
        inclusion_reason="selected_idea_details_and_contract_references",
    )
    _assert_budget_within_limits("prompt_markdown", markdown_report)
    prompt_hash = stable_hash({"markdown": markdown})
    prompt_id = f"prompt_{prompt_hash[:12]}"
    selected_context = {
        "idea_ids": [idea.idea_id for idea in ideas],
        "selector_decision_id": selector_decision.selector_decision_id,
        "baseline_pack_id": (
            baseline_pack.baseline_pack_id if baseline_pack is not None else "baseline_pack_pending"
        ),
    }
    metadata = {
        "schema_version": 1,
        "prompt_id": prompt_id,
        "prompt_hash": prompt_hash,
        "candidate_visible": True,
        "redaction_policy": {
            "promotion_seed_ids": "withheld",
            "hidden_stress_paths": "withheld",
            "promotion_per_seed_traces": "withheld",
        },
        "input_artifact_hashes": dict(sorted(input_artifact_hashes.items())),
        "context_pack_ref": context_pack,
        "context_pack_budget_report": _json_ready_mapping(context_pack_budget_report),
        "selected_context": selected_context,
        "contract_refs": contract_refs,
        "budget_report": {
            "prompt_markdown": markdown_report.model_dump(mode="json"),
        },
        "markdown_path": f"prompts/{prompt_id}.md",
    }
    metadata = _finalize_prompt_metadata_budget(
        metadata,
        budget=metadata_budget,
        raw_source_count=len(metadata),
        included_count=len(metadata),
        omitted_count=0,
    )
    return CodingPromptArtifact(
        prompt_id=prompt_id,
        markdown=markdown,
        metadata=metadata,
        prompt_hash=prompt_hash,
    )


def render_coding_prompt(context: Mapping[str, Any]) -> str:
    """Render the candidate-visible markdown prompt from structured context."""
    lines: list[str] = [
        "# Inventory-Lab Candidate Coding Task",
        "",
        "Implement candidate-local policy/config changes only. The simulator, "
        "evaluator, rollout, feasibility, cost, reward, KPI, graph, demand, "
        "lead-time, and final ranking semantics remain evaluator-owned.",
        "",
        "## Objective",
        "",
        f"- Scenario: {context['scenario']}",
        f"- Primary metric: {context['primary_metric']} (minimize)",
        f"- Candidate family: {context['candidate_family']}",
        f"- Supported representations: {', '.join(context['representations'])}",
        f"- Action shape: {context['action_shape']}",
        "",
        "## Context Pack",
        "",
        *_context_pack_prompt_lines(context["context_pack_ref"]),
        "",
        "## Baseline Evidence",
        "",
    ]
    baseline = context["baseline"]
    lines.extend(
        [
            f"- Baseline pack: {baseline['baseline_pack_id']}",
            f"- Baseline policy: {baseline['baseline_policy_ref']}",
            f"- Metrics: {json.dumps(baseline['metrics'], sort_keys=True)}",
            f"- Known limitations: {json.dumps(baseline['known_limitations'], sort_keys=True)}",
            "",
            "## Selected Ideas",
            "",
        ]
    )
    for idea in context["selected_ideas"]:
        lines.extend(
            [
                f"### {idea['idea_id']}",
                "",
                f"- Mechanism: {idea['mechanism']}",
                f"- Expected KPI impact: {json.dumps(idea['expected_kpi_impact'], sort_keys=True)}",
                f"- Risk: {idea['risk']}",
                f"- Mutation surface: {', '.join(idea['mutation_surface'])}",
                f"- Evidence artifacts: {', '.join(idea['prior_evidence_artifact_ids'])}",
                "",
            ]
        )

    evaluation = context["evaluation_plan"]
    api = context["candidate_api_contract"]
    constraints = context["governance_constraints"]
    contract_refs = context["contract_refs"]
    visible_gates = (
        ", ".join(
            (f"{gate['name']}[{gate['seed_split']}, {gate['action_shape']}, {gate['target']}]")
            for gate in evaluation["candidate_visible_gates"]
        )
        or "none"
    )
    withheld_gates = ", ".join(evaluation["withheld_gate_policy"]["gate_kinds"]) or "none"
    runtime_hot_path_lines: list[str] = []
    hot_path = evaluation.get(RUNTIME_HOT_PATH_CONTRACT_FIELD)
    if isinstance(hot_path, Mapping):
        runtime_hot_path_lines = [
            "## Runtime Hot-Path Contract",
            "",
            (
                f"- {hot_path['contract_name']} from {hot_path['budget_source']} "
                f"for gate {hot_path['gate_name']} ({hot_path['seed_split']})."
            ),
            (
                "- Budget: max_act_time_ratio="
                f"{hot_path['max_act_time_ratio']}, act_timing_warmup="
                f"{hot_path['act_timing_warmup']}, act_timing_repeats="
                f"{hot_path['act_timing_repeats']}, runtime_sync_policy="
                f"{hot_path['runtime_sync_policy']}"
            ),
            (
                "- Timing source: CUDA-visible uses cuda_event and "
                "cuda_runtime_sync_probe with gpu_synchronization_evidence=true; "
                "CPU/non-CUDA uses cpu_perf_counter and cpu_runtime_diagnostic."
            ),
            (
                "- Enforcement: candidate_to_baseline_ratio above "
                "max_act_time_ratio becomes hidden_cpu_sync only with "
                "gpu_synchronization_evidence=true. CPU timing is diagnostic only."
            ),
            "",
        ]
    ts1_neural_contract_lines = _ts1_neural_contract_prompt_lines(
        api.get(TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD)
    )
    lines.extend(
        [
            "## Candidate API Contract",
            "",
            f"- Class: {api['class_name']}",
            f"- reset: {api['reset_signature']}",
            f"- act: {api['act_signature']}",
            f"- Observation contract: {api['observation_contract']}",
            f"- Observation layout: {api['observation_layout']}",
            f"- Return tensor: {api['return_tensor']}",
            (
                "- Action width source: use `context.action_dim` as the source of truth "
                "for the current gate's output width and any final action projection "
                "or action-shaped buffer; do not hard-code alternate visible gate "
                "action shapes."
            ),
            f"- Expected device: {api['expected_device']}",
            f"- Hot-path constraints: {'; '.join(api['hot_path_constraints'])}",
            (
                "- Forbidden direct unsafe calls anywhere in candidate source: "
                f"{', '.join(name + '()' for name in api['forbidden_calls'])}."
            ),
            f"- Eval-mode scope: {api['eval_mode_scope']}",
            "",
            *ts1_neural_contract_lines,
            *runtime_hot_path_lines,
            "## Governance Constraints",
            "",
            f"- Allowed imports: {', '.join(context['allowed_imports'])}",
            f"- Allowed mutation surface: {', '.join(context['allowed_mutation_surface'])}",
            f"- Forbidden surfaces: {', '.join(constraints['forbidden_mutation_surfaces'])}",
            f"- MDP changes allowed: {constraints['mdp_changes_allowed']}",
            f"- Hidden promotion seeds: {constraints['promotion_seed_policy']}",
            "",
            "## Evaluation Plan",
            "",
            f"- Visible gates: {visible_gates}",
            f"- Withheld gates: {withheld_gates}",
            f"- Final ranking: {evaluation['final_ranking']}",
            "",
            "## Contract References",
            "",
            (
                "- Candidate API: "
                f"{contract_refs['candidate_api_contract']['version']} "
                f"{contract_refs['candidate_api_contract']['hash']}"
            ),
            (
                "- Governance: "
                f"{contract_refs['governance_constraints']['version']} "
                f"{contract_refs['governance_constraints']['hash']}"
            ),
            (
                "- Evaluation plan: "
                f"{contract_refs['evaluation_plan']['version']} "
                f"{contract_refs['evaluation_plan']['hash']}"
            ),
            "",
            "## Expected Output",
            "",
            (
                f"- Write `{CANDIDATE_MODULE_PATH}` at the candidate "
                "workspace root. It must contain `CANDIDATE_METADATA` and "
                "`CandidatePolicy`."
            ),
            (
                f"- Write `{CANDIDATE_METADATA_PATH}` at the candidate "
                "workspace root with JSON matching `CANDIDATE_METADATA`."
            ),
            (
                f"- Read `{CANDIDATE_TASK_PACKET_PATH}` and "
                f"`{CANDIDATE_METADATA_TEMPLATE_PATH}` from the workspace before "
                "editing outputs; they are the source of truth for representation, "
                "action format, allowed imports, mutation scope, budgets, and "
                "metadata fields."
            ),
            (
                "- Start `candidate_metadata.json` from "
                f"`{CANDIDATE_METADATA_TEMPLATE_PATH}` and preserve every "
                f"`{CANDIDATE_TASK_PACKET_PATH}` "
                "`expected_outputs.required_metadata_fields` entry, including "
                "lineage, representation, MDP declaration, imports, mutation scope, "
                "device, and budgets."
            ),
            (
                "- Preserve representation-specific static-scan requirements from "
                f"`{CANDIDATE_METADATA_TEMPLATE_PATH}`; neural policy-search "
                "representations must be torch.nn.Module-backed and no "
                "action-scale probes may stand in for centralized_mlp, "
                "decentralized_mlp, or gnn_policy."
            ),
            (
                "- Implement `reset(*, batch_size: int, device: str)` and "
                "`act(observation, context)` directly; do not use "
                ".cpu(), .numpy(), .item(), tolist(), tensor truthiness, "
                "tensor-to-Python conversion, per-environment Python loops, "
                "filesystem, network, subprocess, or agent calls in act()."
            ),
            (
                "- For neural representations, do not call static torch tensor "
                "factories inside `act()`: no `torch.tensor`, `torch.as_tensor`, "
                "`torch.arange`, `torch.linspace`, `torch.zeros`, `torch.ones`, "
                "`torch.full`, `torch.empty`, `torch.rand`, `torch.randn`, or "
                "`torch.Tensor` there. Allocate reusable masks, offsets, and "
                "shape buffers in `reset()`; use existing buffers or same-shape "
                "`*_like`/observation-derived operations in `act()` only when "
                "needed."
            ),
            (
                "- The observation is a flat 2-D torch.Tensor, not a dict, Mapping, "
                "struct, or object with named state fields. It must use "
                "observation values, not only shape, device, or dtype. Use tensor slicing and "
                "`context.observation_dim`, `context.num_nodes`, `context.num_skus`, "
                "and `context.num_retailers` to derive feature widths."
            ),
            (
                "- Derive returned action width and any final action projection "
                "or action-shaped buffer from `context.action_dim`; do not size "
                "TS1 candidates from alternate visible gate action shapes."
            ),
            (
                "- Neural raw representations return output shape (B, |F|) on the "
                "current device; evaluator-owned action decoding converts those raw "
                "values before simulator execution."
            ),
            (
                "- Keep setup outside rollout-facing act: instantiate modules, "
                "static masks, and reusable buffers in `__init__` or `reset`; "
                "the rollout-facing act path must be a vectorized device-native act."
            ),
            (
                f"- Optional notes may be written only to `{CANDIDATE_NOTES_PATH}`; "
                "do not write nested candidate artifact paths."
            ),
            (
                "- The repo harness copies accepted outputs into the task packet "
                "`artifact_output_dir` after validation."
            ),
            "- No hidden seed access or hot-path CPU sync.",
            "",
        ]
    )
    return "\n".join(lines)


def _ts1_neural_contract_prompt_lines(contract: Any) -> list[str]:
    if not isinstance(contract, Mapping):
        return []

    representations = contract.get("policy_search_representations", [])
    if not isinstance(representations, Sequence) or isinstance(representations, (str, bytes)):
        representations = []
    representation_text = ", ".join(str(item) for item in representations) or "none"
    guidance = contract.get("representation_guidance", {})
    guidance_lines: list[str] = []
    if isinstance(guidance, Mapping):
        for representation in TS1_NEURAL_POLICY_REPRESENTATIONS:
            item = guidance.get(representation)
            if isinstance(item, str):
                guidance_lines.append(f"- {representation}: {item}")
                continue
            if isinstance(item, Mapping):
                notes = item.get("implementation_notes", [])
                note_text = (
                    "; ".join(str(note) for note in notes) if isinstance(notes, list) else ""
                )
                guidance_lines.append(
                    "- "
                    f"{representation}: {item.get('module_pattern')}; "
                    f"scope={item.get('observation_scope')}; {note_text}"
                )

    return [
        "## TS1 Neural Implementation Contract",
        "",
        (
            f"- Structured field: `{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}` "
            f"from {contract.get('source', TS1_NEURAL_IMPLEMENTATION_CONTRACT_SOURCE)}."
        ),
        f"- Supported neural policy-search representations: {representation_text}.",
        (
            "- Candidate API: preserve `CandidatePolicy`, `CANDIDATE_METADATA`, "
            "and every metadata preservation field from the task packet template."
        ),
        (
            "- Required inference contract: uses observation values, derives width "
            "from `context.action_dim`, returns output shape (B, |F|), and leaves "
            "evaluator-owned action decoding to the evaluator."
        ),
        (
            "- Neural candidates must be torch.nn.Module-backed with setup outside "
            "rollout-facing act; no action-scale probes or smoke templates may "
            "stand in for these representations."
        ),
        (
            "- Hot path: rollout-facing act must be a vectorized device-native act "
            "with no host synchronization or external side effects."
        ),
        *guidance_lines,
        "",
    ]


def write_prompt_artifacts(
    store: DiscoveryArtifactStore,
    prompt: CodingPromptArtifact,
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> tuple[Path, Path]:
    """Write markdown and JSON prompt artifacts under ``prompts/``."""
    prompt_path = store.path_for(Path("prompts") / f"{prompt.prompt_id}.md")
    metadata_path = store.path_for(Path("prompts") / f"{prompt.prompt_id}.json")
    _assert_text_has_no_hidden_seed_leaks(
        prompt.markdown,
        hidden_seed_ids=hidden_seed_ids,
        artifact_name=prompt_path.name,
    )
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt.markdown + "\n", encoding="utf-8")
    store.write_json(
        Path("prompts") / f"{prompt.prompt_id}.json",
        prompt.metadata,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return prompt_path, metadata_path


def candidate_api_contract(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    """Return the candidate API contract visible in prompts and task packets."""
    contract: dict[str, Any] = {
        "class_name": "CandidatePolicy",
        "reset_signature": "reset(*, batch_size: int, device: str) -> None",
        "act_signature": "act(observation, context) -> torch.Tensor",
        "observation_contract": (
            "observation is a flat 2-D torch.Tensor with shape "
            "(B, context.observation_dim) on the current device; it is not a dict, "
            "Mapping, struct, or object with named state fields"
        ),
        "observation_layout": (
            "flat slices are on-hand inventory [0:N*K], pipeline inventory per node "
            "[N*K:2*N*K], recent lost sales [2*N*K:2*N*K+N_ret*K], and normalized "
            "time in the final scalar; derive N, K, and N_ret from context"
        ),
        "return_tensor": (
            f"finite tensor compatible with shape {discovery_config.candidate.action_shape}; "
            "simulator_action outputs are nonnegative shipment quantities, while "
            "raw_representation outputs are evaluator-decoded logits/raw values and may be "
            "negative before decoding"
        ),
        "action_shape": discovery_config.candidate.action_shape,
        "action_width_source": (
            "context.action_dim is the runtime source of truth for the current "
            "gate's eligible action count |F|; final action projections and "
            "action-shaped buffers must use it instead of hard-coded alternate "
            "visible gate action shapes"
        ),
        "action_semantics": (
            "requested per-edge per-SKU shipment quantities over the compiled eligible action set F"
        ),
        "action_format_semantics": {
            "simulator_action": (
                "candidate returns nonnegative finite shipment quantities with shape "
                f"{discovery_config.candidate.action_shape}"
            ),
            "raw_representation": (
                "candidate returns finite raw logits/features with the configured raw shape; "
                "the evaluator owns nonnegativity decoding before simulator execution"
            ),
        },
        "expected_device": _candidate_expected_device(discovery_config),
        "hot_path_constraints": [
            (
                "no .cpu(), .numpy(), .item(), tolist(), tensor truthiness, "
                "or tensor-to-Python conversion"
            ),
            (
                "for neural representations, no static torch tensor factories "
                "inside act(); allocate reusable masks, offsets, and shape buffers "
                "in reset()"
            ),
            (
                "derive action output width and action-shaped parameters or buffers "
                "from context.action_dim"
            ),
            "no per-environment Python loops in rollout-facing act()",
            "no filesystem, network, subprocess, or agent calls in act()",
        ],
        "forbidden_calls": candidate_forbidden_calls(),
        "eval_mode_scope": (
            "direct Python eval() is forbidden; torch.nn.Module.eval() may be used "
            "only during setup outside rollout-facing act()"
        ),
    }
    if _discovery_config_supports_ts1_neural(discovery_config):
        contract[TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD] = ts1_neural_implementation_contract(
            discovery_config
        )
    return contract


def _discovery_config_supports_ts1_neural(discovery_config: DiscoveryConfig) -> bool:
    return bool(
        set(discovery_config.candidate.policy_search_representations).intersection(
            TS1_NEURAL_POLICY_REPRESENTATIONS
        )
    )


def ts1_neural_implementation_contract(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    """Return the structured TS1 neural implementation contract for the candidate harness."""
    del discovery_config
    contract = Ts1NeuralImplementationContract(
        policy_search_representations=list(TS1_NEURAL_POLICY_REPRESENTATIONS),
        metadata_preservation_fields=[
            "candidate_metadata_template",
            "expected_outputs.required_metadata_fields",
        ],
        observation_contract=("flat 2-D tensor on rollout device; act() uses observation values"),
        output_semantics=("finite raw logits or values over F; evaluator decodes before simulator"),
        rollout_act_forbidden=[
            "host_sync",
            "tensor_to_python",
            "per_environment_loops",
            "external_side_effects",
        ],
        representation_guidance={
            "centralized_mlp": (
                "global Module; values -> context.action_dim; output shape (B, |F|)"
            ),
            "decentralized_mlp": ("role/local Module; vectorized (B, |F|); no per-env loops"),
            "gnn_policy": ("message_passing Module; static graph outside act; flat (B, |F|)"),
        },
        candidate_harness_visibility={
            "direct_skill_file_read_allowed": False,
            "workspace_artifact_required": False,
        },
    )
    return contract.model_dump(mode="json")


def runtime_hot_path_contract(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    """Return the config-sourced candidate-visible runtime hot-path contract."""
    gate = _runtime_hot_path_gate(discovery_config)
    budget = gate.budget
    if budget.max_act_time_ratio is None:
        raise ValueError(
            "runtime_gpu_hot_path budget must set max_act_time_ratio before "
            "candidate-visible contracts can be rendered"
        )
    contract = RuntimeHotPathContract(
        budget_source=RUNTIME_HOT_PATH_BUDGET_SOURCE,
        gate_name=gate.name,
        gate_kind=gate.kind or gate.name,
        seed_split=gate.seed_split,
        timeout_sec=budget.timeout_sec,
        memory_bytes=budget.memory_bytes,
        device=budget.device,
        device_source=budget.device_source,
        num_envs=budget.num_envs,
        episode_horizon=budget.episode_horizon,
        max_act_time_ratio=budget.max_act_time_ratio,
        act_timing_warmup=budget.act_timing_warmup,
        act_timing_repeats=budget.act_timing_repeats,
        runtime_sync_policy=budget.runtime_sync_policy,
    )
    return contract.model_dump(mode="json")


def candidate_metadata_template(
    discovery_config: DiscoveryConfig,
    ideas: Sequence[IdeaRecord],
) -> dict[str, Any]:
    """Return a candidate metadata template constrained to the current phase."""
    representation = _preferred_representation(discovery_config, ideas)
    action_format = _preferred_action_format(discovery_config, representation)
    implementation_mechanism = _preferred_implementation_mechanism(
        discovery_config,
        representation,
    )
    metadata = {
        "family": discovery_config.candidate.family,
        "representation": representation,
        "policy_search_representation": representation,
        "implementation_mechanism": implementation_mechanism,
        "hypothesis": _combined_hypothesis(ideas),
        "mdp_declaration": {
            "state_variables": {"reads": _idea_state_features(ideas), "changes": []},
            "decision_variables": {
                "emits": discovery_config.candidate.action_shape,
                "changes": [],
            },
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": "simulator outputs only", "changes": []},
            "objective_function": {
                "training_proxy": None,
                "final_metric": discovery_config.target.primary_metric,
                "changes": [],
            },
        },
        "allowed_imports": list(discovery_config.candidate.allowed_imports),
        "mutation_scope": list(discovery_config.candidate.mutation_scope),
        "device": _candidate_expected_device(discovery_config),
        "budgets": _candidate_budget_declaration(discovery_config),
        "preflight_budget": candidate_preflight_budget(discovery_config).model_dump(mode="json"),
        "execution_budget": candidate_execution_budget(discovery_config).model_dump(mode="json"),
        "action_format": action_format,
    }
    if representation in NEURAL_POLICY_REPRESENTATIONS:
        metadata.update(
            {
                "uses_observation": True,
                "action_decoder": "evaluator_owned_nonnegativity_decode",
                "feature_contract": _neural_feature_contract(representation, ideas),
            }
        )
    return metadata


def governance_constraints(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    """Return candidate-visible governance constraints for planning artifacts."""
    return {
        "simulator_source_of_truth": True,
        "no_simulator_semantic_changes": True,
        "no_evaluator_loopholes": True,
        "no_hidden_seed_access": True,
        "no_hidden_cpu_sync": True,
        "candidate_writes_only_allowlisted_workspace_outputs": True,
        "artifact_output_dir_written_by_harness": True,
        "mdp_changes_allowed": False,
        "allowed_mutation_surface": list(discovery_config.candidate.mutation_scope),
        "forbidden_mutation_surfaces": forbidden_mutation_surfaces(),
        "promotion_seed_policy": (
            "promotion seed IDs, hidden stress paths, and per-seed promotion traces "
            "are withheld from candidate-visible context"
        ),
    }


def prompt_evaluation_plan(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    """Return seed-redacted evaluation plan metadata for candidate-visible context."""
    visible_splits = set(discovery_config.seeds.candidate_visible_splits)
    visible_gates: list[dict[str, Any]] = []
    withheld_gates: list[str] = []
    runtime_contract = (
        runtime_hot_path_contract(discovery_config)
        if _has_runtime_hot_path_gate(discovery_config)
        else None
    )
    for gate in discovery_config.gates:
        gate_kind = gate.kind or gate.name
        if gate.seed_split in visible_splits:
            visible_gates.append(
                {
                    "name": gate.name,
                    "kind": gate_kind,
                    "seed_split": gate.seed_split,
                    "timeout_sec": gate.budget.timeout_sec,
                    "memory_bytes": gate.budget.memory_bytes,
                    "device": gate.budget.device,
                    "num_envs": gate.budget.num_envs,
                    "episode_horizon": gate.budget.episode_horizon,
                    "target": gate_target(discovery_config, gate),
                    "action_shape": gate_action_shape(discovery_config, gate),
                }
            )
        else:
            withheld_gates.append(gate_kind)
    plan = {
        "primary_metric": discovery_config.target.primary_metric,
        "candidate_visible_gates": visible_gates,
        "withheld_gate_policy": {
            "gate_kinds": sorted(set(withheld_gates)),
            "reason": (
                "held-out promotion seeds and hidden stress details are not candidate-visible"
            ),
        },
        "final_ranking": (
            "Final promotion uses simulator total cost and configured KPIs on held-out "
            "evaluation after review; prompt context is not promotion evidence."
        ),
    }
    if runtime_contract is not None:
        plan[RUNTIME_HOT_PATH_CONTRACT_FIELD] = runtime_contract
    return plan


def _runtime_hot_path_gate(discovery_config: DiscoveryConfig) -> Any:
    for gate in discovery_config.gates:
        if (gate.kind or gate.name) == RUNTIME_HOT_PATH_GATE_KIND:
            return gate
    raise ValueError(
        "DiscoveryConfig must define a runtime_gpu_hot_path gate before "
        "candidate-visible runtime hot-path contracts can be rendered"
    )


def _has_runtime_hot_path_gate(discovery_config: DiscoveryConfig) -> bool:
    return any(
        (gate.kind or gate.name) == RUNTIME_HOT_PATH_GATE_KIND for gate in discovery_config.gates
    )


def prompt_contract_refs(
    *,
    candidate_api: Mapping[str, Any],
    governance: Mapping[str, Any],
    evaluation: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    """Return compact version/hash references for shared prompt contracts."""
    return {
        "candidate_api_contract": {
            "version": "candidate_api_contract.v1",
            "hash": stable_hash(candidate_api),
        },
        "governance_constraints": {
            "version": "governance_constraints.v1",
            "hash": stable_hash(governance),
        },
        "evaluation_plan": {
            "version": "evaluation_plan.v1",
            "hash": stable_hash(evaluation),
        },
    }


def stable_hash(payload: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 hash for JSON-compatible payloads."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _baseline_summary(
    baseline_pack: BaselineEvidencePack | None,
    baseline_pack_path: Path | None,
) -> dict[str, Any]:
    if baseline_pack is None:
        return {
            "baseline_pack_id": "baseline_pack_pending",
            "baseline_policy_ref": "configured experiment policy",
            "baseline_policy_kind": "pending",
            "metrics": {},
            "known_limitations": ["No baseline evidence pack was provided for this task packet."],
            "artifact_path": str(baseline_pack_path) if baseline_pack_path is not None else None,
        }
    return {
        "baseline_pack_id": baseline_pack.baseline_pack_id,
        "baseline_policy_ref": baseline_pack.baseline_policy_ref,
        "baseline_policy_kind": baseline_pack.baseline_policy_kind,
        "metrics": dict(sorted(baseline_pack.metrics.items())),
        "known_limitations": list(baseline_pack.known_limitations),
        "artifact_path": str(baseline_pack_path) if baseline_pack_path is not None else None,
    }


def _idea_prompt_summary(idea: IdeaRecord, *, max_chars: int) -> dict[str, Any]:
    summary = {
        "idea_id": idea.idea_id,
        "mechanism": idea.mechanism,
        "expected_kpi_impact": idea.expected_kpi_impact,
        "novelty_diversity_tag": idea.novelty_diversity_tag,
        "risk": idea.risk,
        "mutation_surface": list(idea.mutation_surface),
        "prior_evidence_artifact_ids": list(idea.prior_evidence_artifact_ids),
        "ablation_requirements": list(idea.ablation_requirements),
        "mdp_grounding": (
            idea.mdp_grounding.model_dump(mode="json") if idea.mdp_grounding is not None else None
        ),
    }
    chars, _ = _json_size(summary)
    if chars <= max_chars:
        return summary
    compact = {
        "idea_id": idea.idea_id,
        "mechanism": _truncate_text(idea.mechanism, max(200, max_chars // 3)),
        "expected_kpi_impact": _truncate_json(idea.expected_kpi_impact, max(120, max_chars // 5)),
        "novelty_diversity_tag": idea.novelty_diversity_tag,
        "risk": _truncate_text(idea.risk, max(120, max_chars // 6)),
        "mutation_surface": list(idea.mutation_surface),
        "prior_evidence_artifact_ids": list(idea.prior_evidence_artifact_ids),
        "ablation_requirements": list(idea.ablation_requirements),
        "mdp_grounding": None,
        "truncation_reason": "max_chars_per_item",
    }
    chars, _ = _json_size(compact)
    if chars > max_chars:
        compact["mechanism"] = _truncate_text(str(compact["mechanism"]), max(80, max_chars // 5))
        compact["expected_kpi_impact"] = "[truncated]"
        compact["risk"] = _truncate_text(str(compact["risk"]), 80)
    return compact


def _selector_prompt_summary(selector_decision: SelectorDecision) -> dict[str, Any]:
    return {
        "selector_decision_id": selector_decision.selector_decision_id,
        "selected_idea_ids": list(selector_decision.selected_idea_ids),
        "selected_candidate_ids": list(selector_decision.selected_candidate_ids),
        "rationale": selector_decision.rationale,
        "diversity_coverage": selector_decision.diversity_coverage,
        "pareto_context": selector_decision.pareto_context,
        "near_miss_context": selector_decision.near_miss_context,
        "interesting_failure_context": selector_decision.interesting_failure_context,
        "next_actions": list(selector_decision.next_actions),
        "combination_plan_id": selector_decision.combination_plan_id,
        "ablation_plan": selector_decision.ablation_plan,
    }


def _context_budget(
    discovery_config: DiscoveryConfig,
    section_name: str,
    default: DiscoveryContextBudgetConfig,
) -> DiscoveryContextBudgetConfig:
    return discovery_config.context_budgets.get(section_name, default)


def _compact_context_pack_ref(context_pack_ref: Mapping[str, Any] | None) -> dict[str, Any]:
    if context_pack_ref is None:
        return {}
    allowed = {
        "context_pack_artifact_id",
        "context_pack_id",
        "context_pack_hash",
        "hash_basis",
        "selected_idea_ids",
        "candidate_evidence_pack_hashes",
        "candidate_evidence_section_count",
    }
    return {
        key: value
        for key, value in dict(context_pack_ref).items()
        if key in allowed and value not in (None, [], {}, "")
    }


def _context_pack_prompt_lines(context_pack_ref: Mapping[str, Any]) -> list[str]:
    if not context_pack_ref:
        return ["- Context pack: not available for this legacy direct task."]
    return [
        "- Context pack artifact: hash-addressed provenance only; do not read "
        "run-dir context or idea artifacts from the candidate harness.",
        f"- Context pack ID: {context_pack_ref.get('context_pack_id')}",
        f"- Context pack hash: {context_pack_ref.get('context_pack_hash')}",
        (
            "- Selected idea IDs: "
            f"{', '.join(str(item) for item in context_pack_ref.get('selected_idea_ids', []))}"
        ),
        (
            "- Candidate evidence packs: "
            + ", ".join(
                str(item) for item in context_pack_ref.get("candidate_evidence_pack_hashes", [])
            )
        ),
    ]


def _json_ready_mapping(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if payload is None:
        return {}
    ready: dict[str, Any] = {}
    for key, value in payload.items():
        if hasattr(value, "model_dump"):
            ready[key] = value.model_dump(mode="json")
        else:
            ready[key] = value
    return ready


def _finalize_prompt_metadata_budget(
    metadata: dict[str, Any],
    *,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    included_count: int,
    omitted_count: int,
) -> dict[str, Any]:
    finalized = dict(metadata)
    for _ in range(3):
        report = _budget_report_for_json(
            finalized,
            budget=budget,
            raw_source_count=raw_source_count,
            included_count=included_count,
            omitted_count=omitted_count,
            inclusion_reason="prompt_metadata_context_pack_and_contract_refs",
        )
        finalized["budget_report"] = {
            **dict(finalized.get("budget_report", {})),
            "prompt_metadata": report.model_dump(mode="json"),
        }
    prompt_metadata_report = DiscoveryContextBudgetReport.model_validate(
        finalized["budget_report"]["prompt_metadata"]
    )
    _assert_budget_within_limits("prompt_metadata", prompt_metadata_report)
    return finalized


def _budget_report_for_text(
    text: str,
    *,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    included_count: int,
    omitted_count: int,
    inclusion_reason: str,
) -> DiscoveryContextBudgetReport:
    return _budget_report(
        emitted_chars=len(text),
        emitted_bytes=len(text.encode("utf-8")),
        budget=budget,
        raw_source_count=raw_source_count,
        included_count=included_count,
        omitted_count=omitted_count,
        inclusion_reason=inclusion_reason,
    )


def _budget_report_for_json(
    payload: Any,
    *,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    included_count: int,
    omitted_count: int,
    inclusion_reason: str,
) -> DiscoveryContextBudgetReport:
    emitted_chars, emitted_bytes = _json_size(payload)
    return _budget_report(
        emitted_chars=emitted_chars,
        emitted_bytes=emitted_bytes,
        budget=budget,
        raw_source_count=raw_source_count,
        included_count=included_count,
        omitted_count=omitted_count,
        inclusion_reason=inclusion_reason,
    )


def _budget_report(
    *,
    emitted_chars: int,
    emitted_bytes: int,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    included_count: int,
    omitted_count: int,
    inclusion_reason: str,
) -> DiscoveryContextBudgetReport:
    truncation_reason: str | None = None
    if included_count > budget.max_items:
        truncation_reason = _append_reason(truncation_reason, "max_items")
    if emitted_chars > budget.max_total_chars:
        truncation_reason = _append_reason(truncation_reason, "max_total_chars")
    if budget.max_bytes is not None and emitted_bytes > budget.max_bytes:
        truncation_reason = _append_reason(truncation_reason, "max_bytes")
    return DiscoveryContextBudgetReport(
        max_items=budget.max_items,
        max_chars_per_item=budget.max_chars_per_item,
        max_total_chars=budget.max_total_chars,
        max_bytes=budget.max_bytes,
        raw_source_count=raw_source_count,
        included_count=included_count,
        omitted_count=omitted_count,
        emitted_chars=emitted_chars,
        emitted_bytes=emitted_bytes,
        truncation_reason=truncation_reason,
        inclusion_reason=inclusion_reason,
    )


def _assert_budget_within_limits(
    section_name: str,
    report: DiscoveryContextBudgetReport,
) -> None:
    failures: list[str] = []
    if report.included_count > report.max_items:
        failures.append(f"items {report.included_count} > {report.max_items}")
    if report.emitted_chars > report.max_total_chars:
        failures.append(f"chars {report.emitted_chars} > {report.max_total_chars}")
    if report.max_bytes is not None and report.emitted_bytes > report.max_bytes:
        failures.append(f"bytes {report.emitted_bytes} > {report.max_bytes}")
    if failures:
        raise ValueError(f"{section_name} exceeds configured budget: {', '.join(failures)}")


def _json_size(payload: Any) -> tuple[int, int]:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return len(rendered), len(rendered.encode("utf-8"))


def _append_reason(existing: str | None, reason: str) -> str:
    if existing is None:
        return reason
    if reason in existing.split("+"):
        return existing
    return f"{existing}+{reason}"


def _truncate_text(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return value[: max(0, max_chars - 15)].rstrip() + " [truncated]"


def _truncate_json(value: Any, max_chars: int) -> str:
    rendered = json.dumps(value, sort_keys=True, default=str)
    return _truncate_text(rendered, max_chars)


def _preferred_representation(
    discovery_config: DiscoveryConfig,
    ideas: Sequence[IdeaRecord],
) -> str:
    preferred = discovery_config.candidate.policy_search_representations
    allowed = set(preferred)
    for idea in ideas:
        if idea.novelty_diversity_tag in allowed:
            return idea.novelty_diversity_tag
        if idea.novelty_diversity_tag in _KNOWN_POLICY_SEARCH_REPRESENTATIONS:
            raise ValueError(
                "selected idea representation is not allowed by discovery config: "
                f"{idea.idea_id} declares {idea.novelty_diversity_tag!r}; allowed "
                f"policy_search_representations={list(preferred)!r}"
            )
    if preferred:
        return preferred[0]
    if discovery_config.candidate.representations:
        return discovery_config.candidate.representations[0]
    return discovery_config.candidate.family


def _preferred_action_format(discovery_config: DiscoveryConfig, representation: str) -> str:
    if representation in SMOKE_ONLY_REPRESENTATIONS:
        if "raw_representation" not in discovery_config.candidate.action_formats:
            raise ValueError(f"{representation} requires raw_representation action format")
        return "raw_representation"
    if representation in NEURAL_POLICY_REPRESENTATIONS:
        if "raw_representation" not in discovery_config.candidate.action_formats:
            raise ValueError(f"{representation} requires raw_representation action format")
        return "raw_representation"
    return discovery_config.candidate.action_formats[0]


def _preferred_implementation_mechanism(
    discovery_config: DiscoveryConfig,
    representation: str,
) -> str:
    if representation in SMOKE_ONLY_REPRESENTATIONS:
        for mechanism in discovery_config.candidate.implementation_mechanisms:
            if mechanism in SMOKE_IMPLEMENTATION_MECHANISMS:
                return mechanism
        raise ValueError(f"{representation} requires a smoke implementation mechanism")
    if representation in NEURAL_POLICY_REPRESENTATIONS:
        for mechanism in discovery_config.candidate.implementation_mechanisms:
            if mechanism in NEURAL_IMPLEMENTATION_MECHANISMS:
                return mechanism
        raise ValueError(
            f"{representation} requires agent_candidate, trainable_module, "
            "or trained_checkpoint implementation mechanism"
        )
    for mechanism in discovery_config.candidate.implementation_mechanisms:
        if mechanism != "builtin_policy":
            return mechanism
    return discovery_config.candidate.implementation_mechanisms[0]


_KNOWN_POLICY_SEARCH_REPRESENTATIONS = NEURAL_POLICY_REPRESENTATIONS | SMOKE_ONLY_REPRESENTATIONS


def _idea_state_features(ideas: Sequence[IdeaRecord]) -> list[str]:
    features: list[str] = []
    for idea in ideas:
        if idea.mdp_grounding is None:
            continue
        for feature in idea.mdp_grounding.state_features:
            if feature not in features:
                features.append(feature)
    return features


def _neural_feature_contract(representation: str, ideas: Sequence[IdeaRecord]) -> dict[str, Any]:
    state_features = _idea_state_features(ideas)
    common: dict[str, Any] = {
        "state_features": state_features,
        "action_decoder": "evaluator_owned_nonnegativity_decode",
    }
    if representation == "centralized_mlp":
        return {
            **common,
            "observation_scope": "global",
        }
    if representation == "decentralized_mlp":
        return {
            **common,
            "observation_scope": "role_scoped",
            "local_features": state_features or ["node_role", "inventory", "pipeline"],
        }
    if representation == "gnn_policy":
        return {
            **common,
            "observation_scope": "graph",
            "graph_features": state_features
            or ["node_features", "edge_features", "sku_features", "eligible_action_index"],
            "message_passing": True,
        }
    return common


def _combined_hypothesis(ideas: Sequence[IdeaRecord]) -> str:
    if len(ideas) == 1:
        return ideas[0].mechanism
    return "Combine selected candidate-local mechanisms: " + "; ".join(
        idea.mechanism for idea in ideas
    )


def candidate_preflight_budget(discovery_config: DiscoveryConfig) -> CandidateGateBudget:
    """Return the candidate-visible static/preflight budget contract."""
    return _candidate_gate_budget(_candidate_preflight_budget_gate(discovery_config))


def candidate_execution_budget(discovery_config: DiscoveryConfig) -> CandidateGateBudget:
    """Return the first candidate-visible execution budget contract."""
    return _candidate_gate_budget(_candidate_execution_budget_gate(discovery_config))


def _candidate_expected_device(discovery_config: DiscoveryConfig) -> str:
    budget = candidate_execution_budget(discovery_config)
    if budget.device is None:
        raise ValueError(
            "candidate execution budget must resolve a literal device before "
            "candidate-visible metadata can be rendered"
        )
    return budget.device


def _candidate_budget_declaration(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    budget = candidate_execution_budget(discovery_config)
    return {
        "timeout_sec": budget.timeout_sec,
        "memory_bytes": budget.memory_bytes,
        "device": budget.device,
    }


def _candidate_preflight_budget_gate(discovery_config: DiscoveryConfig) -> Any:
    for gate in discovery_config.gates:
        if gate.seed_split in discovery_config.seeds.candidate_visible_splits:
            return gate
    return discovery_config.gates[0]


def _candidate_execution_budget_gate(discovery_config: DiscoveryConfig) -> Any:
    visible_splits = set(discovery_config.seeds.candidate_visible_splits)
    for gate in discovery_config.gates:
        if gate.seed_split in visible_splits and _gate_kind(gate) != "static_scan":
            return gate
    for gate in discovery_config.gates:
        if _gate_kind(gate) != "static_scan":
            return gate
    return _candidate_preflight_budget_gate(discovery_config)


def _candidate_gate_budget(gate: Any) -> CandidateGateBudget:
    return CandidateGateBudget(
        gate_name=gate.name,
        gate_kind=_gate_kind(gate),
        seed_split=gate.seed_split,
        timeout_sec=gate.budget.timeout_sec,
        memory_bytes=gate.budget.memory_bytes,
        device=gate.budget.device,
        device_source=gate.budget.device_source,
    )


def _gate_kind(gate: Any) -> str:
    return gate.kind or gate.name


def _assert_text_has_no_hidden_seed_leaks(
    text: str,
    *,
    hidden_seed_ids: Iterable[int],
    artifact_name: str,
) -> None:
    leaked = find_seed_id_leaks(text, hidden_seed_ids)
    if leaked:
        raise DiscoveryArtifactSeedLeakError(
            artifact_name=artifact_name,
            leaked_seed_ids=leaked,
        )


__all__ = [
    "CodingPromptArtifact",
    "build_coding_prompt_artifact",
    "candidate_api_contract",
    "candidate_execution_budget",
    "candidate_metadata_template",
    "candidate_preflight_budget",
    "governance_constraints",
    "prompt_contract_refs",
    "prompt_evaluation_plan",
    "render_coding_prompt",
    "runtime_hot_path_contract",
    "stable_hash",
    "ts1_neural_implementation_contract",
    "write_prompt_artifacts",
]
