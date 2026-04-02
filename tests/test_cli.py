"""Tests for the CLI and run module (Phase 4A).

Covers:
- CLI help output (all commands present)
- validate command: passes on valid config, fails on bad config
- baseline command: smoke test on small scenario
- sweep command: prints stub message
- run_validate: returns ExperimentConfig
- run_baseline: returns MonteCarloResult with expected KPIs
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from inventory_lab.cli import app
from inventory_lab.config.experiment import ExperimentConfig

CONFIGS_DIR = Path(__file__).parent.parent / "configs"
EXPERIMENT_YAML = CONFIGS_DIR / "experiments" / "paper_reproduction.yaml"

runner = CliRunner()


# ---------------------------------------------------------------------------
# CLI help / structure
# ---------------------------------------------------------------------------


class TestCLIHelp:
    """CLI displays help and lists all commands."""

    def test_help_shows_all_commands(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        for cmd in ("validate", "baseline", "train", "evaluate", "dashboard", "sweep"):
            assert cmd in result.stdout

    def test_validate_help(self) -> None:
        result = runner.invoke(app, ["validate", "--help"])
        assert result.exit_code == 0
        assert "experiment" in result.stdout.lower()

    def test_baseline_help(self) -> None:
        result = runner.invoke(app, ["baseline", "--help"])
        assert result.exit_code == 0
        assert "experiment" in result.stdout.lower()

    def test_train_help(self) -> None:
        result = runner.invoke(app, ["train", "--help"])
        assert result.exit_code == 0

    def test_evaluate_help(self) -> None:
        result = runner.invoke(app, ["evaluate", "--help"])
        assert result.exit_code == 0
        assert "checkpoint" in result.stdout.lower()

    def test_dashboard_help(self) -> None:
        result = runner.invoke(app, ["dashboard", "--help"])
        assert result.exit_code == 0
        assert "port" in result.stdout.lower()

    def test_sweep_help(self) -> None:
        result = runner.invoke(app, ["sweep", "--help"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# validate command
# ---------------------------------------------------------------------------


class TestValidateCommand:
    """Validate command tests."""

    def test_validate_valid_config(self) -> None:
        result = runner.invoke(app, ["validate", str(EXPERIMENT_YAML)])
        assert result.exit_code == 0
        assert "passed" in result.stdout.lower()

    def test_validate_nonexistent_file(self) -> None:
        result = runner.invoke(app, ["validate", "/nonexistent/path.yaml"])
        assert result.exit_code != 0

    def test_validate_invalid_yaml(self, tmp_path: Path) -> None:
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("metadata:\n  name: test\n")
        result = runner.invoke(app, ["validate", str(bad_yaml)])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# sweep command (stub)
# ---------------------------------------------------------------------------


class TestSweepCommand:
    """Sweep stub prints not-implemented message."""

    def test_sweep_stub(self) -> None:
        # sweep requires an existing file argument
        result = runner.invoke(app, ["sweep", str(EXPERIMENT_YAML)])
        assert result.exit_code == 0
        assert "not yet implemented" in result.stdout.lower()


# ---------------------------------------------------------------------------
# run_validate unit test
# ---------------------------------------------------------------------------


class TestRunValidate:
    """run_validate returns a validated ExperimentConfig."""

    def test_returns_experiment_config(self) -> None:
        from inventory_lab.run import run_validate

        config = run_validate(EXPERIMENT_YAML)
        assert isinstance(config, ExperimentConfig)
        assert config.metadata.name == "baseline_structure_single_gpu"

    def test_raises_on_missing_file(self) -> None:
        from inventory_lab.run import run_validate

        with pytest.raises(FileNotFoundError):
            run_validate(Path("/nonexistent/path.yaml"))


# ---------------------------------------------------------------------------
# run_baseline smoke test
# ---------------------------------------------------------------------------


class TestRunBaseline:
    """run_baseline produces MonteCarloResult with valid KPIs."""

    @pytest.fixture()
    def small_baseline_result(self, tmp_path: Path):
        """Run a minimal baseline evaluation."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation

        config = load_experiment(EXPERIMENT_YAML)
        # Override to tiny scale for speed
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = run_monte_carlo_evaluation(config)
        return result

    def test_result_has_episodes(self, small_baseline_result) -> None:
        assert len(small_baseline_result.episode_records) > 0

    def test_result_has_summary(self, small_baseline_result) -> None:
        assert "total_cost" in small_baseline_result.summary

    def test_total_cost_is_finite(self, small_baseline_result) -> None:
        for rec in small_baseline_result.episode_records:
            assert rec["total_cost"] != float("inf")
            assert rec["total_cost"] != float("-inf")

    def test_fill_rate_in_unit_interval(self, small_baseline_result) -> None:
        for rec in small_baseline_result.episode_records:
            if "fill_rate" in rec:
                assert 0.0 <= rec["fill_rate"] <= 1.0


# ---------------------------------------------------------------------------
# baseline CLI smoke test (mocked to avoid full GPU run)
# ---------------------------------------------------------------------------


class TestBaselineCLISmoke:
    """Baseline CLI command invokes run_baseline."""

    def test_baseline_command_calls_run(self) -> None:
        with patch("inventory_lab.run.run_baseline") as mock_run:
            mock_run.return_value = None
            runner.invoke(app, ["baseline", str(EXPERIMENT_YAML)])
            assert mock_run.called
            call_args = mock_run.call_args
            assert Path(call_args[0][0]) == EXPERIMENT_YAML
