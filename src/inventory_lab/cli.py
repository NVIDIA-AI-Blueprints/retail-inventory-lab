"""Typer CLI for inventory-lab.

Commands
--------
- ``inventory-lab validate <experiment.yaml>``
- ``inventory-lab validate-multinode <experiment.yaml> --output-dir <shared_dir>``
- ``inventory-lab baseline <experiment.yaml>`` (alias for evaluate without checkpoint)
- ``inventory-lab train <experiment.yaml>``
- ``inventory-lab evaluate <experiment.yaml> [--checkpoint <path>]``
- ``inventory-lab discover-contract-check <discovery.yaml>``
- ``inventory-lab discover-baseline <discovery.yaml>``
- ``inventory-lab discover-evaluate <discovery.yaml> --candidate <path|builtin:id>``
- ``inventory-lab discover-review <discovery.yaml> --candidate <path|builtin:id>``
- ``inventory-lab discover-suggest <discovery.yaml>``
- ``inventory-lab discover-plan-candidates <discovery.yaml>``
  (selector, combinations, prompts, and task packets)
- ``inventory-lab discover-implement-candidate <discovery.yaml>``
- ``inventory-lab discover-trainable-checkpoint <discovery.yaml>``
- ``inventory-lab discover-run <discovery.yaml>``
- ``inventory-lab discover-ts2-pass-through <discovery.yaml> <run-dir>``
- ``inventory-lab discover-analyze <run-dir>``
- ``inventory-lab discover-human-decision <run-dir> <candidate-node-id>``
- ``inventory-lab discover-select-candidate <run-dir>``
- ``inventory-lab discover-promote <run-dir> <candidate-node-id>``
- ``inventory-lab discover-final-report <discovery.yaml> <run-dir>``
- ``inventory-lab discover-workflow-once <discovery.yaml>``
- ``inventory-lab discover-until-winner <discovery.yaml>``
- ``inventory-lab artifact-browser [artifact-root] [--port PORT]``
- ``inventory-lab dashboard <results-dir> [--port PORT]``
- ``inventory-lab sweep <sweep.yaml>`` (stub)
"""

from __future__ import annotations

import json
import logging
import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler

from inventory_lab.discovery.workflow import (
    DEFAULT_CONTRACT_CHECK_OUTPUT,
    DEFAULT_DISCOVERY_RUN_DIR,
    DEFAULT_WINNER_SEARCH_DIR,
)

app = typer.Typer(
    name="inventory-lab",
    help="GPU-native tensorized simulator for multi-echelon inventory control.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
)

console = Console()


class ContractCheckOutput(StrEnum):
    """Output modes for contract-check stdout."""

    human = "human"
    json = "json"


def _diagnostic_line(diagnostic: object) -> str:
    missing = getattr(diagnostic, "missing_or_invalid_field", None) or "n/a"
    return (
        f"{getattr(diagnostic, 'code', 'UNKNOWN')} "
        f"[{getattr(diagnostic, 'severity', 'unknown')}] "
        f"field={missing} "
        f"producer={getattr(diagnostic, 'producer', 'unknown')} "
        f"consumer={getattr(diagnostic, 'consumer', 'unknown')} "
        f"owner={getattr(diagnostic, 'owner', 'unknown')} "
        f"path={getattr(diagnostic, 'path_or_command', 'unknown')}: "
        f"{getattr(diagnostic, 'redacted_remediation_hint', '')}"
    )


def _print_diagnostic_summaries(
    diagnostics: list[object],
    *,
    detail_path: Path | str | None,
    max_items: int = 5,
) -> None:
    if not diagnostics:
        return
    console.print("[yellow]Diagnostics:[/yellow]")
    for diagnostic in diagnostics[:max_items]:
        console.print(f"- {_diagnostic_line(diagnostic)}")
    if len(diagnostics) > max_items:
        console.print(f"- ... {len(diagnostics) - max_items} more diagnostics")
    if detail_path is not None:
        console.print(f"Full diagnostic JSON: {detail_path}")


# ---------------------------------------------------------------------------
# Reusable Annotated types (avoids B008 by not calling typer.* in defaults)
# ---------------------------------------------------------------------------

ExperimentArg = Annotated[
    Path, typer.Argument(help="Path to experiment YAML file.", exists=True, readable=True)
]
VerboseOpt = Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")]
OutputDirOpt = Annotated[
    Path | None, typer.Option("--output-dir", "-o", help="Output directory for results.")
]
TrajectoriesOpt = Annotated[
    bool, typer.Option("--trajectories", help="Store per-step trajectory snapshots.")
]
RequiredOutputDirOpt = Annotated[
    Path,
    typer.Option(
        "--output-dir",
        "-o",
        help="Shared checkpoint/log directory visible from every distributed rank.",
        file_okay=False,
    ),
]
DiscoveryArg = Annotated[
    Path, typer.Argument(help="Path to discovery YAML file.", exists=True, readable=True)
]
DiscoveryRunDirArg = Annotated[
    Path,
    typer.Argument(
        help="Discovery run directory containing candidate and experiment-tree artifacts.",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
    ),
]
CandidateNodeArg = Annotated[
    str,
    typer.Argument(
        help=(
            "Runner candidate node id to package for human promotion review. Use 'auto' "
            "to select the single promotion-reviewed eligible candidate."
        )
    ),
]
PromotionOutputOpt = Annotated[
    Path | None,
    typer.Option(
        "--output",
        "-o",
        help="Output directory for champion_review.json and champion_pr.md.",
        file_okay=False,
    ),
]
ValidationCommandOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--validation-command",
        help="Additional validation command to include in the champion PR draft.",
    ),
]
PromotionRiskOpt = Annotated[
    list[str] | None,
    typer.Option("--risk", help="Additional known risk to include in the champion PR draft."),
]
FinalReportOutputOpt = Annotated[
    Path | None,
    typer.Option(
        "--output",
        "-o",
        help="Output directory for final_findings_report.json and final_findings_report.md.",
        file_okay=False,
    ),
]
WorkflowOutputOpt = Annotated[
    Path,
    typer.Option(
        "--output",
        "-o",
        help="Discovery run directory for the full workflow attempt.",
        file_okay=False,
    ),
]
WorkflowOutputRootOpt = Annotated[
    Path,
    typer.Option(
        "--output-root",
        "-o",
        help="Root directory for repeated full-workflow attempts.",
        file_okay=False,
    ),
]
WorkflowContractCheckOutputOpt = Annotated[
    Path,
    typer.Option(
        "--contract-check-output",
        help="Path for the workflow contract preflight JSON report.",
        dir_okay=False,
    ),
]
WorkflowMaxCandidatesOpt = Annotated[
    int | None,
    typer.Option(
        "--candidate-budget",
        "--max-candidates",
        help=(
            "Override automation.candidate_budget; total evaluated candidates for "
            "workflow runner steps. Omit to use the discovery config default. "
            "This is not the completed-NN target; workflow.target_nn_candidates is."
        ),
    ),
]
WorkflowMaxWorkersOpt = Annotated[
    int,
    typer.Option("--max-workers", help="Local evaluator workers for workflow runner steps."),
]
WorkflowIdeaIdOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--idea-id",
        help=(
            "Specific idea ID to plan; repeatable. Defaults to the first active idea "
            "from the generated idea catalog."
        ),
    ),
]
WorkflowTrainingExperimentOpt = Annotated[
    Path | None,
    typer.Option(
        "--training-experiment",
        help=(
            "Training experiment YAML for the ranking trainable-checkpoint stage. "
            "Omit to use the workflow's compute-aware default."
        ),
        exists=True,
        readable=True,
    ),
]
WorkflowDocsCheckOpt = Annotated[
    bool,
    typer.Option(
        "--docs-check/--skip-docs-check",
        help="Run scripts/check_discovery_docs.py before live workflow work.",
    ),
]
WorkflowResumeOpt = Annotated[
    bool,
    typer.Option("--resume/--no-resume", help="Resume runner state in the workflow run dir."),
]
WorkflowMaxAttemptsOpt = Annotated[
    int | None,
    typer.Option(
        "--max-attempts",
        help="Optional cap for discover-until-winner attempts; omit to run until a winner.",
    ),
]
ContractCheckRunDirOpt = Annotated[
    Path | None,
    typer.Option(
        "--run-dir",
        help="Optional discovery run directory to inspect for artifact-contract parity.",
        file_okay=False,
    ),
]
ContractCheckOutputOpt = Annotated[
    Path | None,
    typer.Option(
        "--output",
        "-o",
        help="Optional path for the machine-readable JSON contract-check report.",
        dir_okay=False,
    ),
]
ContractCheckFormatOpt = Annotated[
    ContractCheckOutput,
    typer.Option(
        "--format",
        help="Stdout output mode for the contract-check report.",
    ),
]
ArtifactRootArg = Annotated[
    Path,
    typer.Argument(
        help="Artifact root or run directory to browse.",
        file_okay=False,
        dir_okay=True,
    ),
]
AgentWorkflowConfigOpt = Annotated[
    Path | None,
    typer.Option(
        "--agent-workflow-config",
        help=(
            "Optional agent-runtime workflow YAML override. Suggest/analyze default to Deep Agents."
        ),
        exists=True,
        readable=True,
    ),
]


def _setup_logging(verbose: bool = False) -> None:
    rank = int(os.environ.get("RANK", "0") or "0")
    level = logging.WARNING if rank != 0 else (logging.DEBUG if verbose else logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
        force=True,
    )


def _resolve_cli_agent_workflow_config(
    agent_workflow_config: Path | None,
) -> Path | None:
    return agent_workflow_config


def _exit_with_error(
    prefix: str,
    exc: Exception,
    *,
    verbose: bool,
    print_error: bool = True,
) -> None:
    if print_error:
        console.print(f"{prefix} {exc}")
        if verbose:
            console.print_exception(show_locals=False)
    raise typer.Exit(code=1) from None


class HumanDecisionChoice(StrEnum):
    """CLI choice values for explicit human decisions."""

    accepted = "accepted"
    rejected = "rejected"


class PromotionEligibilityChoice(StrEnum):
    """CLI choice values for candidate eligibility selection."""

    promotion_reviewed = "promotion-reviewed"
    ts2_finalist = "ts2-finalist"


class CandidateSelectionOutput(StrEnum):
    """Output modes for candidate selection."""

    json = "json"
    id = "id"
    candidate_ref = "candidate-ref"


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


@app.command()
def validate(
    experiment_yaml: ExperimentArg,
    verbose: VerboseOpt = False,
) -> None:
    """Validate an experiment config (schema + graph consistency)."""
    _setup_logging(verbose)
    from inventory_lab.run import run_validate

    try:
        config = run_validate(experiment_yaml)
        console.print(f"[green]Validation passed:[/green] {config.metadata.name}")
    except Exception as exc:
        _exit_with_error("[red]Validation failed:[/red]", exc, verbose=verbose)


@app.command("validate-multinode")
def validate_multinode(
    experiment_yaml: ExperimentArg,
    output_dir: RequiredOutputDirOpt,
    verbose: VerboseOpt = False,
) -> None:
    """Validate multi-node DDP launch prerequisites."""
    _setup_logging(verbose)
    from inventory_lab.run import run_validate_multinode

    rank = int(os.environ.get("RANK", "0") or "0")
    try:
        result = run_validate_multinode(experiment_yaml, output_dir=output_dir)
        if rank == 0:
            console.print(
                "[green]Multi-node validation passed:[/green] "
                f"{result['experiment_name']} "
                f"(world_size={result['world_size']}, output_dir={output_dir})"
            )
    except Exception as exc:
        _exit_with_error(
            "[red]Multi-node validation failed:[/red]",
            exc,
            verbose=verbose,
            print_error=rank == 0,
        )


# ---------------------------------------------------------------------------
# baseline
# ---------------------------------------------------------------------------


@app.command()
def baseline(
    experiment_yaml: ExperimentArg,
    output_dir: OutputDirOpt = None,
    trajectories: TrajectoriesOpt = False,
    verbose: VerboseOpt = False,
) -> None:
    """Run (s,S) baseline Monte Carlo evaluation."""
    _setup_logging(verbose)
    from inventory_lab.run import run_baseline

    try:
        run_baseline(
            experiment_yaml,
            output_dir=output_dir,
            store_trajectories=trajectories,
        )
    except Exception as exc:
        _exit_with_error("[red]Baseline failed:[/red]", exc, verbose=verbose)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


ResumeFromOpt = Annotated[
    Path | None,
    typer.Option(
        "--resume-from",
        help="Resume from a checkpoint file or run directory (latest checkpoint_*.pt).",
    ),
]


@app.command()
def train(
    experiment_yaml: ExperimentArg,
    output_dir: OutputDirOpt = None,
    resume_from: ResumeFromOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Run PPO training."""
    _setup_logging(verbose)
    from inventory_lab.run import run_train

    try:
        run_train(experiment_yaml, output_dir=output_dir, resume_from=resume_from)
    except Exception as exc:
        _exit_with_error("[red]Training failed:[/red]", exc, verbose=verbose)


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


@app.command()
def evaluate(
    experiment_yaml: ExperimentArg,
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", "-c", help="Path to policy checkpoint.", exists=True),
    ] = None,
    model_uri: Annotated[
        str | None,
        typer.Option(
            "--model-uri",
            help=(
                "MLflow model URI to load instead of a local checkpoint "
                "(e.g. models:/<name>/Production, models:/<name>/3, "
                "runs:/<run_id>/policy). Mutually exclusive with --checkpoint."
            ),
        ),
    ] = None,
    output_dir: OutputDirOpt = None,
    trajectories: TrajectoriesOpt = False,
    verbose: VerboseOpt = False,
) -> None:
    """Evaluate a policy via Monte Carlo rollouts.

    Policy source precedence: ``--model-uri`` > ``--checkpoint`` > ``(s, S)``
    baseline from config.

    With ``--output-dir``, saves ``summary.json``, ``episodes.parquet``, and
    ``node_sku_kpis.parquet`` under ``<output_dir>/<experiment_name>/<timestamp>/``
    for ``inventory-lab dashboard``.
    """
    _setup_logging(verbose)
    from inventory_lab.run import run_evaluate

    try:
        run_evaluate(
            experiment_yaml,
            checkpoint=checkpoint,
            output_dir=output_dir,
            store_trajectories=trajectories,
            model_uri=model_uri,
        )
    except Exception as exc:
        _exit_with_error("[red]Evaluation failed:[/red]", exc, verbose=verbose)


# ---------------------------------------------------------------------------
# discover-contract-check
# ---------------------------------------------------------------------------


@app.command("discover-contract-check")
def discover_contract_check(
    discovery_yaml: DiscoveryArg,
    run_dir: ContractCheckRunDirOpt = None,
    output: ContractCheckOutputOpt = None,
    output_format: ContractCheckFormatOpt = ContractCheckOutput.human,
    verbose: VerboseOpt = False,
) -> None:
    """Run the offline discovery producer/consumer contract preflight."""
    _setup_logging(verbose)
    from inventory_lab.discovery.contract_check import (
        report_exit_code,
        report_to_human,
        report_to_json,
        run_discovery_contract_check,
    )

    try:
        report = run_discovery_contract_check(discovery_yaml, run_dir=run_dir)
        json_report = report_to_json(report)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json_report + "\n", encoding="utf-8")
        if output_format == ContractCheckOutput.json:
            console.out(json_report)
        else:
            console.out(report_to_human(report))
            if output is not None:
                console.out(f"JSON report: {output}")
        raise typer.Exit(code=report_exit_code(report))
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(
            f"[red]Contract check failed before producing a report:[/red] {type(exc).__name__}"
        )
        if verbose:
            console.print_exception(show_locals=False)
        raise typer.Exit(code=3) from None


# ---------------------------------------------------------------------------
# discover-evaluate
# ---------------------------------------------------------------------------


@app.command("discover-baseline")
def discover_baseline(
    discovery_yaml: DiscoveryArg,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output run directory for baseline evidence artifacts.",
            file_okay=False,
        ),
    ],
    gate: Annotated[
        str | None,
        typer.Option(
            "--gate",
            help=(
                "Optional rollout gate name. Defaults to baseline_smoke when configured "
                "to avoid expensive ranking gates."
            ),
        ),
    ] = None,
    baseline_policy_ref: Annotated[
        Path | None,
        typer.Option(
            "--baseline-policy-ref",
            help="Optional baseline policy YAML override; defaults to the experiment policy.",
            exists=True,
            readable=True,
        ),
    ] = None,
    verbose: VerboseOpt = False,
) -> None:
    """Create a discovery baseline evidence pack."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_baseline

    command_argv = [
        "inventory-lab",
        "discover-baseline",
        str(discovery_yaml),
        "--output",
        str(output),
    ]
    if gate is not None:
        command_argv.extend(["--gate", gate])
    if baseline_policy_ref is not None:
        command_argv.extend(["--baseline-policy-ref", str(baseline_policy_ref)])
    try:
        result = run_discover_baseline(
            discovery_yaml,
            output=output,
            gate=gate,
            baseline_policy_ref=baseline_policy_ref,
            command_argv=command_argv,
        )
        console.print(
            f"[green]Discovery baseline pack written:[/green] {result.baseline_pack_path}"
        )
    except Exception as exc:
        _exit_with_error("[red]Discovery baseline failed:[/red]", exc, verbose=verbose)


@app.command("discover-evaluate")
def discover_evaluate(
    discovery_yaml: DiscoveryArg,
    candidate: Annotated[
        str,
        typer.Option(
            "--candidate",
            "-c",
            help="Candidate Python file or built-in id such as builtin:no_order.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output score JSON path or run directory under artifacts/discovery.",
        ),
    ],
    gate: Annotated[
        str | None,
        typer.Option("--gate", help="Optional gate name. Defaults to the TS1 search gate."),
    ] = None,
    legacy_review_compatibility: Annotated[
        bool,
        typer.Option(
            "--legacy-review-compatibility",
            help="Bypass the accepted-review requirement for legacy diagnostics.",
        ),
    ] = False,
    single_gate: Annotated[
        bool,
        typer.Option(
            "--single-gate",
            help="Run only the selected gate instead of the configured cascade.",
        ),
    ] = False,
    verbose: VerboseOpt = False,
) -> None:
    """Evaluate a discovery candidate with the configured discovery gate cascade."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_evaluate

    try:
        result = run_discover_evaluate(
            discovery_yaml,
            candidate=candidate,
            output=output,
            gate=gate,
            legacy_review_compatibility=legacy_review_compatibility,
            gate_execution_mode="single_gate" if single_gate else "cascade",
        )
        if result.score.status == "passed":
            console.print(f"[green]Discovery evaluation passed:[/green] {result.score_path}")
        else:
            console.print(
                "[red]Discovery evaluation failed:[/red] "
                f"{result.score.failure_category}: {result.score.failure_reason}"
            )
            console.print(f"Score written to {result.score_path}")
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        _exit_with_error("[red]Discovery evaluation failed:[/red]", exc, verbose=verbose)


@app.command("discover-review")
def discover_review(
    discovery_yaml: DiscoveryArg,
    candidate: Annotated[
        str,
        typer.Option(
            "--candidate",
            "-c",
            help="Candidate Python file or built-in id such as builtin:no_order.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output review JSON path or run directory under artifacts/discovery.",
        ),
    ],
    gate: Annotated[
        str | None,
        typer.Option("--gate", help="Optional gate name. Defaults to the TS1 search gate."),
    ] = None,
    task_packet_id: Annotated[
        str | None,
        typer.Option(
            "--task-packet-id",
            help="Task packet id to store in the review record when candidate metadata lacks one.",
        ),
    ] = None,
    verbose: VerboseOpt = False,
) -> None:
    """Write a pre-simulation review record for a discovery candidate."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_review

    try:
        result = run_discover_review(
            discovery_yaml,
            candidate=candidate,
            output=output,
            gate=gate,
            task_packet_id=task_packet_id,
        )
        if result.review_record.review_status == "accepted":
            console.print(f"[green]Discovery review accepted:[/green] {result.review_path}")
        else:
            console.print(
                f"[red]Discovery review rejected:[/red] {result.review_record.failure_categories}"
            )
            console.print(f"Review written to {result.review_path}")
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        _exit_with_error("[red]Discovery review failed:[/red]", exc, verbose=verbose)


@app.command("discover-suggest")
def discover_suggest(
    discovery_yaml: DiscoveryArg,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Discovery run directory for idea artifacts.",
            file_okay=False,
        ),
    ],
    baseline_pack: Annotated[
        Path | None,
        typer.Option(
            "--baseline-pack",
            help="Optional baseline_evidence_pack.json to cite as idea evidence.",
            exists=True,
            readable=True,
        ),
    ] = None,
    idea_budget: Annotated[
        int,
        typer.Option("--idea-budget", help="Maximum number of agent-generated ideas to accept."),
    ] = 4,
    user_preference_tag: Annotated[
        list[str] | None,
        typer.Option("--user-preference-tag", help="Preference tag to copy into idea records."),
    ] = None,
    agent_workflow_config: AgentWorkflowConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Run mandatory agent idea discovery and write idea artifacts."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_suggest

    try:
        result = run_discover_suggest(
            discovery_yaml,
            output=output,
            baseline_pack=baseline_pack,
            idea_budget=idea_budget,
            user_preference_tags=user_preference_tag,
            agent_workflow_config=_resolve_cli_agent_workflow_config(agent_workflow_config),
        )
        console.print(
            "[green]Discovery ideas written:[/green] "
            f"{len(result.ideas)} ideas, index {result.index_path}"
        )
    except Exception as exc:
        _exit_with_error("[red]TS2 pass-through failed:[/red]", exc, verbose=verbose)


@app.command("discover-plan-candidates")
def discover_plan_candidates(
    discovery_yaml: DiscoveryArg,
    run_dir: Annotated[
        Path,
        typer.Option(
            "--run-dir",
            "-r",
            help="Discovery run directory containing ideas and optional candidate store.",
            file_okay=False,
            exists=True,
        ),
    ],
    idea_id: Annotated[
        list[str] | None,
        typer.Option("--idea-id", help="Specific idea ID to include; repeatable."),
    ] = None,
    idea_budget: Annotated[
        int,
        typer.Option("--idea-budget", help="Maximum selected ideas."),
    ] = 4,
    candidate_budget: Annotated[
        int,
        typer.Option(
            "--candidate-budget",
            help="Number of task packets to materialize for implementation handoff.",
        ),
    ] = 4,
    combine: Annotated[
        bool,
        typer.Option("--combine/--no-combine", help="Write compatible combination plan."),
    ] = True,
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive",
            help="Prompt for explicit human idea selection before writing the selector decision.",
        ),
    ] = False,
    user_preference_tag: Annotated[
        list[str] | None,
        typer.Option("--user-preference-tag", help="Preference tag for selector ranking."),
    ] = None,
    baseline_pack: Annotated[
        Path | None,
        typer.Option(
            "--baseline-pack",
            help="Optional baseline_evidence_pack.json to cite in task packets.",
            exists=True,
            readable=True,
        ),
    ] = None,
    agent_workflow_config: AgentWorkflowConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Run mandatory agent selector, prompt, and task-packet planning."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_plan_candidates

    try:
        selected_idea_ids = _interactive_idea_ids(run_dir, idea_id) if interactive else idea_id
        result = run_discover_plan_candidates(
            discovery_yaml,
            run_dir=run_dir,
            idea_ids=selected_idea_ids,
            idea_budget=idea_budget,
            candidate_budget=candidate_budget,
            combine=combine,
            user_preference_tags=user_preference_tag,
            baseline_pack=baseline_pack,
            interactive=interactive,
            agent_workflow_config=_resolve_cli_agent_workflow_config(agent_workflow_config),
        )
        console.print(
            f"[green]Discovery candidate plan written:[/green] {result.selector_decision_path}"
        )
        if result.context_pack_path is not None:
            console.print(f"Context pack: {result.context_pack_path}")
        if result.combination_plan_path is not None:
            console.print(f"Combination plan: {result.combination_plan_path}")
        if result.task_packet_bundle is not None:
            console.print(f"Prompt: {result.task_packet_bundle.prompt_path}")
            console.print(f"Task packet: {result.task_packet_bundle.task_packet_path}")
        if len(getattr(result, "task_packet_bundles", [])) > 1:
            console.print("Task packets:")
            for bundle in result.task_packet_bundles:
                console.print(f"- {bundle.task_packet_path}")
        if result.interactive_selection_path is not None:
            console.print(f"Interactive selection: {result.interactive_selection_path}")
    except Exception as exc:
        _exit_with_error(
            "[red]Discovery candidate planning failed:[/red]",
            exc,
            verbose=verbose,
        )


def _interactive_idea_ids(run_dir: Path, idea_ids: list[str] | None) -> list[str]:
    if idea_ids:
        return idea_ids
    from inventory_lab.discovery.ideas import IdeaCatalog

    ideas = IdeaCatalog(run_dir).active_selection(max_items=10_000).ideas
    if not ideas:
        raise ValueError(f"no active ideas found in live index under {run_dir / 'ideas'}")
    console.print("Available ideas:")
    for idea in ideas:
        console.print(f"- {idea.idea_id}: {idea.novelty_diversity_tag}")
    raw = typer.prompt("Select idea ids, comma-separated")
    selected = [item.strip() for item in raw.split(",") if item.strip()]
    if not selected:
        raise ValueError("interactive selection requires at least one idea id")
    return selected


@app.command("discover-implement-candidate")
def discover_implement_candidate(
    discovery_yaml: DiscoveryArg,
    run_dir: Annotated[
        Path,
        typer.Option(
            "--run-dir",
            "-r",
            help="Discovery run directory containing task packet and prompt artifacts.",
            exists=True,
            file_okay=False,
            dir_okay=True,
        ),
    ],
    task_packet: Annotated[
        str,
        typer.Option(
            "--task-packet",
            help="Task packet id or run-dir-relative task packet JSON path.",
        ),
    ],
    gate: Annotated[
        str | None,
        typer.Option("--gate", help="Optional review/evaluator gate name."),
    ] = None,
    legacy_review_compatibility: Annotated[
        bool,
        typer.Option(
            "--legacy-review-compatibility",
            help="Allow evaluator handoff even when the standalone review rejects.",
        ),
    ] = False,
    single_gate: Annotated[
        bool,
        typer.Option(
            "--single-gate",
            help="Run only the selected evaluator gate instead of the configured cascade.",
        ),
    ] = False,
    agent_workflow_config: AgentWorkflowConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Implement one planned candidate through agent workflow, harness, and evaluation."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_implement_candidate

    try:
        result = run_discover_implement_candidate(
            discovery_yaml,
            run_dir=run_dir,
            task_packet=task_packet,
            gate=gate,
            legacy_review_compatibility=legacy_review_compatibility,
            gate_execution_mode="single_gate" if single_gate else "cascade",
            agent_workflow_config=_resolve_cli_agent_workflow_config(agent_workflow_config),
        )
        harness_result = result.candidate_harness_result
        if harness_result.run_record.status != "succeeded":
            runtime = getattr(
                harness_result.run_record,
                "candidate_harness_runtime",
                "candidate_harness",
            )
            console.print(
                f"[red]Candidate implementation failed ({runtime}):[/red] "
                f"{harness_result.run_record.failure_category}: "
                f"{harness_result.run_record.failure_reason}"
            )
            console.print(f"Handoff written to {result.handoff_path}")
            raise typer.Exit(code=1)
        if (
            result.review_result is None
            or result.review_result.review_record.review_status != "accepted"
        ) and not legacy_review_compatibility:
            categories = (
                []
                if result.review_result is None
                else result.review_result.review_record.failure_categories
            )
            console.print(f"[red]Discovery review rejected:[/red] {categories}")
            console.print(f"Handoff written to {result.handoff_path}")
            raise typer.Exit(code=1)
        if result.evaluation_result is None:
            console.print("[red]Discovery evaluation skipped.[/red]")
            console.print(f"Handoff written to {result.handoff_path}")
            raise typer.Exit(code=1)
        if result.evaluation_result.score.status == "passed":
            console.print(
                "[green]Discovery implementation evaluated:[/green] "
                f"{result.evaluation_result.score_path}"
            )
            console.print(f"Handoff written to {result.handoff_path}")
        else:
            console.print(
                "[red]Discovery evaluation failed:[/red] "
                f"{result.evaluation_result.score.failure_category}: "
                f"{result.evaluation_result.score.failure_reason}"
            )
            console.print(f"Handoff written to {result.handoff_path}")
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        _exit_with_error(
            "[red]Discovery implementation failed:[/red]",
            exc,
            verbose=verbose,
        )


@app.command("discover-trainable-checkpoint")
def discover_trainable_checkpoint(
    discovery_yaml: DiscoveryArg,
    run_dir: Annotated[
        Path,
        typer.Option(
            "--run-dir",
            "-r",
            "--output",
            "-o",
            help="Discovery run directory that receives checkpoint, store, and evidence artifacts.",
            file_okay=False,
        ),
    ],
    training_experiment: Annotated[
        Path | None,
        typer.Option(
            "--training-experiment",
            help=(
                "Training experiment YAML. Defaults to target.experiment from the discovery config."
            ),
            exists=True,
            readable=True,
        ),
    ] = None,
    stage: Annotated[
        str,
        typer.Option(
            "--stage",
            help="Trainable stage to run; ranking workflow defaults to ts1_ranking_training.",
        ),
    ] = "ts1_ranking_training",
    representation: Annotated[
        str,
        typer.Option(
            "--representation",
            help="Policy-search representation for the trained checkpoint candidate.",
        ),
    ] = "centralized_mlp",
    gate: Annotated[
        str | None,
        typer.Option(
            "--gate",
            help="Evaluator gate override. Defaults to trainable.<stage>.gate_name.",
        ),
    ] = None,
    candidate_id: Annotated[
        str | None,
        typer.Option(
            "--candidate-id",
            help="Optional stable candidate node id for the generated checkpoint workflow.",
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Read any existing candidate_store.json before assigning the next node id.",
        ),
    ] = True,
    verbose: VerboseOpt = False,
) -> None:
    """Train and evaluate a ranking-stage checkpoint-backed discovery candidate."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_trainable_checkpoint

    try:
        result = run_discover_trainable_checkpoint(
            discovery_yaml,
            run_dir=run_dir,
            training_experiment=training_experiment,
            stage=stage,
            representation=representation,
            gate=gate,
            candidate_id=candidate_id,
            resume=resume,
        )
        if result.evaluation_result.score.status == "passed":
            console.print(
                "[green]Trainable checkpoint workflow passed:[/green] "
                f"{result.evaluation_result.score_path}"
            )
            console.print(f"Workflow record: {result.workflow_record_path}")
            if result.checkpoint_candidate_path is not None:
                console.print(f"Checkpoint candidate: {result.checkpoint_candidate_path}")
        else:
            score = result.evaluation_result.score
            console.print(
                "[red]Trainable checkpoint workflow failed:[/red] "
                f"{score.failure_category}: {score.failure_reason}"
            )
            console.print(f"Workflow record: {result.workflow_record_path}")
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        _exit_with_error(
            "[red]Trainable checkpoint workflow failed:[/red]",
            exc,
            verbose=verbose,
        )


@app.command("discover-run")
def discover_run(
    discovery_yaml: DiscoveryArg,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Discovery runner output directory under artifacts/discovery.",
            file_okay=False,
        ),
    ],
    max_candidates: Annotated[
        int | None,
        typer.Option(
            "--max-candidates",
            "--candidate-budget",
            help=(
                "Override automation.candidate_budget; total evaluated candidates "
                "to retain in the run."
            ),
        ),
    ] = None,
    automation_level: Annotated[
        str | None,
        typer.Option(
            "--automation-level",
            help="Override automation.automation_level: manual, assisted, or adaptive.",
        ),
    ] = None,
    wall_clock_budget_sec: Annotated[
        float | None,
        typer.Option(
            "--wall-clock-budget-sec",
            help="Override automation.wall_clock_budget_sec.",
        ),
    ] = None,
    gpu_hour_budget: Annotated[
        float | None,
        typer.Option("--gpu-hour-budget", help="Override automation.gpu_hour_budget."),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", help="Override automation.batch_size."),
    ] = None,
    planning_interval: Annotated[
        int | None,
        typer.Option(
            "--planning-interval",
            help="Override automation.planning_interval.",
        ),
    ] = None,
    max_failure_rate: Annotated[
        float | None,
        typer.Option(
            "--max-failure-rate",
            help="Override automation.max_failure_rate stop condition.",
        ),
    ] = None,
    max_repeated_failures: Annotated[
        int | None,
        typer.Option(
            "--max-repeated-failures",
            help="Override automation.max_repeated_failures stop condition.",
        ),
    ] = None,
    max_no_improvement_batches: Annotated[
        int | None,
        typer.Option(
            "--max-no-improvement-batches",
            help="Override automation.max_no_improvement_batches stop condition.",
        ),
    ] = None,
    max_workers: Annotated[
        int,
        typer.Option("--max-workers", help="Local evaluator workers for concurrent candidates."),
    ] = 1,
    gate: Annotated[
        str | None,
        typer.Option("--gate", help="Optional evaluator gate name for each candidate."),
    ] = None,
    single_gate: Annotated[
        bool,
        typer.Option(
            "--single-gate",
            help="Run only the selected evaluator gate instead of the configured cascade.",
        ),
    ] = False,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume an existing runner store if present."),
    ] = True,
    verbose: VerboseOpt = False,
) -> None:
    """Run discovery candidates and write experiment-tree artifacts."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discovery_runner

    try:
        automation_overrides = {
            key: value
            for key, value in {
                "automation_level": automation_level,
                "wall_clock_budget_sec": wall_clock_budget_sec,
                "gpu_hour_budget": gpu_hour_budget,
                "batch_size": batch_size,
                "planning_interval": planning_interval,
                "max_failure_rate": max_failure_rate,
                "max_repeated_failures": max_repeated_failures,
                "max_no_improvement_batches": max_no_improvement_batches,
            }.items()
            if value is not None
        }
        result = run_discovery_runner(
            discovery_yaml,
            output=output,
            max_candidates=max_candidates,
            gate=gate,
            gate_execution_mode="single_gate" if single_gate else "cascade",
            resume=resume,
            max_workers=max_workers,
            automation_overrides=automation_overrides or None,
        )
        console.print(
            "[green]Discovery runner finished:[/green] "
            f"{len(result.nodes)} stored candidates, summary {result.summary_path}"
        )
        summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
        progress = summary.get("nn_study_progress")
        if isinstance(progress, dict):
            console.print(
                "NN study progress: "
                f"{progress.get('completed_count')}/{progress.get('target_nn_candidates')} "
                "completed TS1 neural candidates"
            )
    except Exception as exc:
        _exit_with_error("[red]Discovery runner failed:[/red]", exc, verbose=verbose)


@app.command("discover-ts2-pass-through")
def discover_ts2_pass_through(
    discovery_yaml: DiscoveryArg,
    run_dir: DiscoveryRunDirArg,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for TS2 pass-through results. Defaults to <run-dir>/ts2_stress.",
            file_okay=False,
        ),
    ] = None,
    verbose: VerboseOpt = False,
) -> None:
    """Run TS2 stress for every artifact-resolved TS1-passing NN candidate."""
    _setup_logging(verbose)
    from inventory_lab.discovery.runner import run_ts2_pass_through

    try:
        manifest = run_ts2_pass_through(
            discovery_yaml,
            run_dir=run_dir,
            output=output,
        )
        console.print(
            "[green]TS2 pass-through complete:[/green] "
            f"{manifest.counts['passed']} passed, "
            f"{manifest.counts['failed']} failed, "
            f"{manifest.counts['excluded']} excluded"
        )
        console.print(f"Manifest: {manifest.artifact_paths['manifest']}")
        excluded_diagnostics = [
            diagnostic
            for result in manifest.candidate_results
            if result.status == "excluded"
            for diagnostic in result.diagnostics
        ]
        if excluded_diagnostics:
            _print_diagnostic_summaries(
                excluded_diagnostics,
                detail_path=manifest.artifact_paths["manifest"],
            )
    except Exception as exc:
        _exit_with_error("[red]Discovery suggest failed:[/red]", exc, verbose=verbose)


@app.command("discover-analyze")
def discover_analyze(
    run_dir: DiscoveryRunDirArg,
    candidate_id: Annotated[
        list[str] | None,
        typer.Option("--candidate-id", help="Runner candidate node id to analyze; repeatable."),
    ] = None,
    all_evaluated: Annotated[
        bool,
        typer.Option(
            "--all-evaluated",
            help="Analyze only evaluated candidates when no candidate ids are provided.",
        ),
    ] = False,
    human_note: Annotated[
        str | None,
        typer.Option("--human-note", help="Optional human note copied into analysis reports."),
    ] = None,
    agent_workflow_config: AgentWorkflowConfigOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Run mandatory agent analysis and append solution-memory records."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_analyze

    try:
        result = run_discover_analyze(
            run_dir,
            candidate_ids=candidate_id,
            all_evaluated=all_evaluated,
            human_notes=human_note,
            agent_workflow_config=_resolve_cli_agent_workflow_config(agent_workflow_config),
        )
        console.print(
            "[green]Discovery analysis written:[/green] "
            f"{len(result.candidate_results)} reports, summary {result.summary_path}"
        )
        console.print(f"Solution database: {result.solution_database.database_path}")
        if result.analysis_evidence_pack_path is not None:
            console.print(f"Analysis evidence pack: {result.analysis_evidence_pack_path}")
    except Exception as exc:
        _exit_with_error("[red]Discovery analysis failed:[/red]", exc, verbose=verbose)


@app.command("discover-human-decision")
def discover_human_decision(
    run_dir: DiscoveryRunDirArg,
    candidate_node_id: CandidateNodeArg,
    decision: Annotated[
        HumanDecisionChoice,
        typer.Option("--decision", help="Human decision: accepted or rejected."),
    ],
    reviewer: Annotated[
        str,
        typer.Option("--reviewer", help="Reviewer identity to store in the decision artifact."),
    ],
    rationale: Annotated[
        str,
        typer.Option("--rationale", help="Human-readable reason for the decision."),
    ],
    verbose: VerboseOpt = False,
) -> None:
    """Record an explicit human accept/reject decision."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_human_decision

    try:
        result = run_discover_human_decision(
            run_dir,
            candidate_id=candidate_node_id,
            decision=decision.value,
            reviewer=reviewer,
            rationale=rationale,
        )
        console.print(
            "[green]Human decision recorded:[/green] "
            f"{result.decision_record.candidate_status} at {result.decision_path}"
        )
    except Exception as exc:
        _exit_with_error("[red]Human decision failed:[/red]", exc, verbose=verbose)


@app.command("discover-select-candidate")
def discover_select_candidate(
    run_dir: DiscoveryRunDirArg,
    eligibility: Annotated[
        PromotionEligibilityChoice,
        typer.Option(
            "--eligibility",
            help="Eligibility policy to apply when selecting a candidate.",
        ),
    ] = PromotionEligibilityChoice.promotion_reviewed,
    output_format: Annotated[
        CandidateSelectionOutput,
        typer.Option(
            "--format",
            help=(
                "Output mode: json for structured explanation, id for shell use, "
                "or candidate-ref for TS2 finalist evaluation."
            ),
        ),
    ] = CandidateSelectionOutput.json,
    verbose: VerboseOpt = False,
) -> None:
    """Select one candidate from typed discovery artifacts."""
    _setup_logging(verbose)
    from inventory_lab.discovery.selector import (
        PromotionEligibilitySelectionError,
        select_promotion_review_candidate,
        select_ts2_finalist_candidate,
    )

    try:
        if eligibility == PromotionEligibilityChoice.promotion_reviewed:
            result = select_promotion_review_candidate(run_dir)
            selected_id = result.selected_candidate_id
            selected_ref = None
        elif eligibility == PromotionEligibilityChoice.ts2_finalist:
            result = select_ts2_finalist_candidate(run_dir)
            selected_id = result.selected_candidate_id
            selected_ref = result.selected_candidate_ref
        else:
            raise ValueError(f"unsupported eligibility policy: {eligibility}")
        if output_format == CandidateSelectionOutput.id:
            console.print(selected_id)
            return
        if output_format == CandidateSelectionOutput.candidate_ref:
            if selected_ref is None:
                raise ValueError(
                    "--format candidate-ref is only supported with --eligibility ts2-finalist"
                )
            console.print(selected_ref)
            return
        console.print(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    except PromotionEligibilitySelectionError as exc:
        payload = {
            "schema_version": 1,
            "eligibility": eligibility.value,
            "status": "blocked",
            "message": str(exc),
            "candidates": [candidate.model_dump(mode="json") for candidate in exc.candidates],
        }
        console.print(json.dumps(payload, indent=2, sort_keys=True))
        raise typer.Exit(code=1) from None
    except Exception as exc:
        _exit_with_error("[red]Candidate selection failed:[/red]", exc, verbose=verbose)


@app.command("discover-promote")
def discover_promote(
    run_dir: DiscoveryRunDirArg,
    candidate_node_id: CandidateNodeArg,
    output: PromotionOutputOpt = None,
    validation_command: ValidationCommandOpt = None,
    risk: PromotionRiskOpt = None,
    agent_workflow_config: AgentWorkflowConfigOpt = None,
    allow_blocked: Annotated[
        bool,
        typer.Option(
            "--allow-blocked",
            help=(
                "Exit zero after writing a blocked promotion package. This does not "
                "approve or promote the candidate."
            ),
        ),
    ] = False,
    verbose: VerboseOpt = False,
) -> None:
    """Run mandatory agent champion promotion drafting."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discovery_promote

    try:
        result = run_discovery_promote(
            run_dir,
            candidate_node_id=candidate_node_id,
            output=output,
            validation_commands=validation_command,
            risks=risk,
            agent_workflow_config=_resolve_cli_agent_workflow_config(agent_workflow_config),
        )
        if result.artifact.status == "needs_human_review":
            console.print(
                "[green]Champion promotion package ready for human review:[/green] "
                f"{result.pr_body_path}"
            )
        else:
            console.print(
                f"[yellow]Champion promotion package blocked:[/yellow] "
                f"{result.review_artifact_path}"
            )
            if not allow_blocked:
                raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        _exit_with_error("[red]Discovery promotion failed:[/red]", exc, verbose=verbose)


@app.command("discover-final-report")
def discover_final_report(
    discovery_yaml: DiscoveryArg,
    run_dir: DiscoveryRunDirArg,
    output: FinalReportOutputOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Generate the artifact-backed final findings report."""
    _setup_logging(verbose)
    from inventory_lab.run import run_discover_final_report

    try:
        result = run_discover_final_report(
            discovery_yaml,
            run_dir,
            output=output,
        )
        console.print(f"[green]Final findings report written:[/green] {result.report_path}")
        console.print(f"Markdown report: {result.markdown_path}")
        console.print(f"Classification: {result.report.classification}")
        console.print(f"Promotion package status: {result.report.promotion_package.status}")
        if result.report.classification in {"blocked_environment", "blocked_artifact_contract"}:
            _print_diagnostic_summaries(
                list(result.report.diagnostics),
                detail_path=result.report_path,
            )
    except Exception as exc:
        _exit_with_error("[red]Final findings report failed:[/red]", exc, verbose=verbose)


@app.command("discover-workflow-once")
def discover_workflow_once(
    discovery_yaml: DiscoveryArg,
    output: WorkflowOutputOpt = DEFAULT_DISCOVERY_RUN_DIR,
    contract_check_output: WorkflowContractCheckOutputOpt = DEFAULT_CONTRACT_CHECK_OUTPUT,
    max_candidates: WorkflowMaxCandidatesOpt = None,
    max_workers: WorkflowMaxWorkersOpt = 1,
    idea_id: WorkflowIdeaIdOpt = None,
    training_experiment: WorkflowTrainingExperimentOpt = None,
    run_docs_check: WorkflowDocsCheckOpt = True,
    resume: WorkflowResumeOpt = True,
    verbose: VerboseOpt = False,
) -> None:
    """Run the full discovery workflow once and generate the final report."""
    _setup_logging(verbose)
    from inventory_lab.discovery.workflow import (
        DiscoveryWorkflowError,
        workflow_result_success_blocker,
    )
    from inventory_lab.run import run_discovery_workflow_once

    try:
        result = run_discovery_workflow_once(
            discovery_yaml,
            output=output,
            contract_check_output=contract_check_output,
            max_candidates=max_candidates,
            max_workers=max_workers,
            idea_ids=idea_id,
            training_experiment=training_experiment,
            run_docs_check=run_docs_check,
            resume=resume,
        )
        _print_workflow_once_result(result)
        success_blocker = workflow_result_success_blocker(result)
        if success_blocker is not None:
            console.print(f"[red]Workflow success contract unsatisfied:[/red] {success_blocker}")
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except DiscoveryWorkflowError as exc:
        _exit_with_error(
            f"[red]Discovery workflow failed at {exc.step_name}:[/red]",
            exc.cause if isinstance(exc.cause, Exception) else exc,
            verbose=verbose,
        )
    except Exception as exc:
        _exit_with_error("[red]Discovery workflow failed:[/red]", exc, verbose=verbose)


@app.command("discover-until-winner")
def discover_until_winner(
    discovery_yaml: DiscoveryArg,
    output_root: WorkflowOutputRootOpt = DEFAULT_WINNER_SEARCH_DIR,
    contract_check_output: WorkflowContractCheckOutputOpt = DEFAULT_CONTRACT_CHECK_OUTPUT,
    max_attempts: WorkflowMaxAttemptsOpt = None,
    max_candidates: WorkflowMaxCandidatesOpt = None,
    max_workers: WorkflowMaxWorkersOpt = 1,
    idea_id: WorkflowIdeaIdOpt = None,
    training_experiment: WorkflowTrainingExperimentOpt = None,
    run_docs_check: WorkflowDocsCheckOpt = True,
    resume: WorkflowResumeOpt = True,
    verbose: VerboseOpt = False,
) -> None:
    """Run full discovery workflow attempts until a TS1+TS2 baseline winner exists."""
    _setup_logging(verbose)
    from inventory_lab.discovery.workflow import (
        DiscoveryWorkflowError,
        workflow_result_success_blocker,
    )
    from inventory_lab.run import run_discovery_until_winner

    try:
        result = run_discovery_until_winner(
            discovery_yaml,
            output_root=output_root,
            max_attempts=max_attempts,
            contract_check_output=contract_check_output,
            max_candidates=max_candidates,
            max_workers=max_workers,
            idea_ids=idea_id,
            training_experiment=training_experiment,
            run_docs_check=run_docs_check,
            resume=resume,
        )
        final_attempt = result.final_attempt
        _print_workflow_once_result(final_attempt)
        success_blocker = workflow_result_success_blocker(final_attempt)
        if success_blocker is not None:
            console.print(f"[red]Workflow success contract unsatisfied:[/red] {success_blocker}")
            raise typer.Exit(code=1)
        if result.status == "winner_found":
            console.print(
                "[green]TS1+TS2 baseline winner found:[/green] "
                f"{', '.join(result.winner_candidate_ids)}"
            )
            console.print(f"Attempts: {len(result.attempts)}")
            return
        console.print("[yellow]No TS1+TS2 baseline winner found before max attempts.[/yellow]")
        console.print(f"Attempts: {len(result.attempts)}")
        raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except DiscoveryWorkflowError as exc:
        _exit_with_error(
            f"[red]Discovery winner loop failed at {exc.step_name}:[/red]",
            exc.cause if isinstance(exc.cause, Exception) else exc,
            verbose=verbose,
        )
    except Exception as exc:
        _exit_with_error("[red]Discovery winner loop failed:[/red]", exc, verbose=verbose)


def _print_workflow_once_result(result: object) -> None:
    console.print(f"[green]Final findings report written:[/green] {result.final_report_path}")
    console.print(f"Markdown report: {result.markdown_report_path}")
    console.print(f"Classification: {result.classification}")
    target_summary = getattr(result, "target_count_summary", None)
    if target_summary is not None:
        completed = _target_summary_value(target_summary, "completed_nn_candidates")
        target = _target_summary_value(target_summary, "target_nn_candidates")
        satisfied = _target_summary_value(target_summary, "target_nn_candidates_satisfied")
        source_path = _target_summary_value(target_summary, "source_path")
        console.print(
            "NN target evidence: "
            f"{completed}/{target} completed TS1 neural candidates; "
            f"satisfied={satisfied}; source={source_path}"
        )
    if result.winner_found:
        console.print(
            "[green]TS1+TS2 baseline winner candidates:[/green] "
            f"{', '.join(result.winner_candidate_ids)}"
        )
    else:
        console.print("[yellow]No candidate beat the TS1 baseline and passed TS2.[/yellow]")
    console.print(f"Workflow steps: {len(result.steps)}")


def _target_summary_value(summary: object, key: str) -> object:
    if isinstance(summary, dict):
        return summary.get(key)
    return getattr(summary, key, None)


# ---------------------------------------------------------------------------
# artifact-browser
# ---------------------------------------------------------------------------


@app.command("artifact-browser")
def artifact_browser(
    artifact_root: ArtifactRootArg = Path("artifacts"),
    port: Annotated[int, typer.Option("--port", "-p", help="Port for the browser.")] = 8051,
    debug: Annotated[bool, typer.Option("--debug", help="Run Dash in debug mode.")] = False,
    agent_copilot: Annotated[
        bool,
        typer.Option(
            "--agent-copilot/--no-agent-copilot",
            help="Enable artifact-grounded agent copilot controls.",
        ),
    ] = False,
    agent_endpoint_class: Annotated[
        str,
        typer.Option(
            "--agent-endpoint-class",
            help=("Agent endpoint class: mock, nvidia_inference_api, nim, or openai_compatible."),
        ),
    ] = "mock",
    agent_model_profile: Annotated[
        str | None,
        typer.Option("--agent-model-profile", help="Agent model/profile name for audit records."),
    ] = None,
    agent_audit_root: Annotated[
        Path | None,
        typer.Option(
            "--agent-audit-root",
            help="Optional root for persisted agent action-card artifacts.",
            file_okay=False,
        ),
    ] = None,
) -> None:
    """Launch the read-only discovery and evaluation artifact browser."""
    _setup_logging()
    from inventory_lab.researcher_ui.agent_copilot import AgentCopilotSettings
    from inventory_lab.researcher_ui.app import create_app

    agent_settings = None
    if agent_copilot:
        endpoint_class = (
            agent_endpoint_class
            if agent_endpoint_class in {"mock", "nvidia_inference_api", "nim", "openai_compatible"}
            else "mock"
        )
        agent_settings = AgentCopilotSettings(
            enabled=True,
            model_profile=agent_model_profile or endpoint_class,
            endpoint_class=endpoint_class,  # type: ignore[arg-type]
            permissions="propose_only",
            audit_root=str(agent_audit_root) if agent_audit_root is not None else None,
            disabled_reason=None,
        )

    app_ = create_app(artifact_root, agent_settings=agent_settings)
    console.print(f"Starting artifact browser on port {port}")
    app_.run(debug=debug, port=port)


# ---------------------------------------------------------------------------
# register-policy (MLflow Model Registry promotion)
# ---------------------------------------------------------------------------


@app.command("register-policy")
def register_policy(
    run_id: Annotated[
        str, typer.Argument(help="MLflow run id whose ``policy/`` artifact to register.")
    ],
    name: Annotated[
        str | None,
        typer.Option(
            "--name",
            help="Registered model name (default: derived from run params).",
        ),
    ] = None,
    stage: Annotated[
        str,
        typer.Option(
            "--stage",
            help="Stage to transition the new version into (Staging/Production/Archived/None).",
        ),
    ] = "Staging",
    artifact_path: Annotated[
        str,
        typer.Option(
            "--artifact-path",
            help="Run-relative artifact path that contains the logged model.",
        ),
    ] = "policy",
    verbose: VerboseOpt = False,
) -> None:
    """Promote a run's logged policy into the MLflow Model Registry."""
    _setup_logging(verbose)
    from inventory_lab.run import run_register_policy

    try:
        info = run_register_policy(
            run_id=run_id,
            name=name,
            stage=stage,
            artifact_path=artifact_path,
        )
        console.print(
            f"[green]Registered:[/green] {info['name']} "
            f"version {info['version']} -> stage [bold]{info['stage']}[/bold]"
        )
        console.print(f"  source: {info['source']}")
    except Exception as exc:
        _exit_with_error("[red]register-policy failed:[/red]", exc, verbose=verbose)


# ---------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------


@app.command()
def dashboard(
    results_dir: Annotated[
        Path, typer.Argument(help="Path to evaluation results directory.", exists=True)
    ],
    context_dir: Annotated[
        Path | None,
        typer.Option(
            "--context-dir",
            help="Optional evaluator context directory with score.json and candidate_record.json.",
            exists=True,
            file_okay=False,
            dir_okay=True,
        ),
    ] = None,
    port: Annotated[int, typer.Option("--port", "-p", help="Port for the dashboard.")] = 8050,
    debug: Annotated[bool, typer.Option("--debug", help="Run Dash in debug mode.")] = False,
) -> None:
    """Launch the KPI dashboard."""
    _setup_logging()
    from inventory_lab.dashboard.app import create_app

    app_ = create_app(results_dir, context_dir=context_dir)
    console.print(f"Starting dashboard on port {port}")
    app_.run(debug=debug, port=port)


# ---------------------------------------------------------------------------
# sweep (stub)
# ---------------------------------------------------------------------------


@app.command()
def sweep(
    sweep_yaml: Annotated[
        Path, typer.Argument(help="Path to sweep config YAML.", exists=True, readable=True)
    ],
    output_dir: OutputDirOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Run a hyperparameter sweep via Ray Tune."""
    _setup_logging(verbose)
    from inventory_lab.run import run_sweep

    try:
        result = run_sweep(
            sweep_yaml,
            output_dir=str(output_dir) if output_dir else None,
        )
        console.print(
            f"[green]Sweep complete:[/green] {result.num_trials} trials, "
            f"best {result.best_metric:.4f}"
        )
        if result.best_config:
            console.print(f"Best config: {result.best_config}")
        if result.best_checkpoint_path:
            console.print(f"Best checkpoint: {result.best_checkpoint_path}")
    except ImportError as exc:
        _exit_with_error("[red]Missing dependency:[/red]", exc, verbose=verbose)
    except Exception as exc:
        _exit_with_error("[red]Sweep failed:[/red]", exc, verbose=verbose)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point (called by ``inventory-lab`` console script)."""
    app()


if __name__ == "__main__":
    main()
