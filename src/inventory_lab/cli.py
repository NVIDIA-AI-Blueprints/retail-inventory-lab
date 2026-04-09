"""Typer CLI for inventory-lab.

Commands
--------
- ``inventory-lab validate <experiment.yaml>``
- ``inventory-lab baseline <experiment.yaml>`` (alias for evaluate without checkpoint)
- ``inventory-lab train <experiment.yaml>``
- ``inventory-lab evaluate <experiment.yaml> [--checkpoint <path>]``
- ``inventory-lab dashboard <results-dir> [--port PORT]``
- ``inventory-lab sweep <sweep.yaml>`` (stub)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler

app = typer.Typer(
    name="inventory-lab",
    help="GPU-native tensorized simulator for multi-echelon inventory control.",
    add_completion=False,
    no_args_is_help=True,
)

console = Console()

# ---------------------------------------------------------------------------
# Reusable Annotated types (avoids B008 by not calling typer.* in defaults)
# ---------------------------------------------------------------------------

ExperimentArg = Annotated[
    Path, typer.Argument(help="Path to experiment YAML file.", exists=True, readable=True)
]
VerboseOpt = Annotated[
    bool, typer.Option("--verbose", "-v", help="Enable debug logging.")
]
OutputDirOpt = Annotated[
    Path | None, typer.Option("--output-dir", "-o", help="Output directory for results.")
]
TrajectoriesOpt = Annotated[
    bool, typer.Option("--trajectories", help="Store per-step trajectory snapshots.")
]


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
        force=True,
    )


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
        console.print(f"[red]Validation failed:[/red] {exc}")
        raise typer.Exit(code=1) from None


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
        console.print(f"[red]Baseline failed:[/red] {exc}")
        raise typer.Exit(code=1) from None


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
        console.print(f"[red]Training failed:[/red] {exc}")
        raise typer.Exit(code=1) from None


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
    output_dir: OutputDirOpt = None,
    trajectories: TrajectoriesOpt = False,
    verbose: VerboseOpt = False,
) -> None:
    """Evaluate a policy via Monte Carlo rollouts.

    Without ``--checkpoint``, runs the (s,S) baseline policy from config.
    With ``--checkpoint <path>``, loads a trained MLP policy.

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
        )
    except Exception as exc:
        console.print(f"[red]Evaluation failed:[/red] {exc}")
        raise typer.Exit(code=1) from None


# ---------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------


@app.command()
def dashboard(
    results_dir: Annotated[
        Path, typer.Argument(help="Path to evaluation results directory.", exists=True)
    ],
    port: Annotated[int, typer.Option("--port", "-p", help="Port for the dashboard.")] = 8050,
    debug: Annotated[bool, typer.Option("--debug", help="Run Dash in debug mode.")] = False,
) -> None:
    """Launch the KPI dashboard."""
    _setup_logging()
    from inventory_lab.dashboard.app import create_app

    app_ = create_app(results_dir)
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
        console.print(f"[red]Missing dependency:[/red] {exc}")
        raise typer.Exit(code=1) from None
    except Exception as exc:
        console.print(f"[red]Sweep failed:[/red] {exc}")
        raise typer.Exit(code=1) from None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point (called by ``inventory-lab`` console script)."""
    app()


if __name__ == "__main__":
    main()
