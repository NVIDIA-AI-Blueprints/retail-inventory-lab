"""Dash app factory, layout composition, and server config.

Launch::

    python -m inventory_lab.dashboard.app <results-dir> [--port 8050]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
from dash import html

from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data

_log = logging.getLogger(__name__)


def create_app(results_dir: str | Path) -> dash.Dash:
    """Create and configure the Dash application.

    Parameters
    ----------
    results_dir:
        Path to the evaluation results directory.

    Returns
    -------
    dash.Dash
        Configured Dash application ready to run.
    """
    # Load and cache data before creating the app
    data = load_artifacts(results_dir)
    set_cached_data(data)

    app = dash.Dash(
        __name__,
        use_pages=True,
        pages_folder=str(Path(__file__).parent / "pages"),
        external_stylesheets=[dbc.themes.DARKLY],
        suppress_callback_exceptions=True,
    )

    app.layout = dbc.Container(
        [
            dbc.NavbarSimple(
                brand="Inventory Lab — KPI Dashboard",
                brand_href="/",
                color="primary",
                dark=True,
                children=[
                    dbc.NavItem(dbc.NavLink("Overview", href="/")),
                    dbc.NavItem(dbc.NavLink("Distributions", href="/distributions")),
                    dbc.NavItem(dbc.NavLink("Node & SKU", href="/node-sku")),
                    dbc.NavItem(dbc.NavLink("Trajectories", href="/trajectories")),
                    dbc.NavItem(dbc.NavLink("Realizations", href="/realizations")),
                ],
            ),
            dbc.Container(
                dash.page_container,
                fluid=True,
                className="mt-4",
            ),
            html.Footer(
                html.Small(f"Results: {data.results_dir}"),
                className="text-muted mt-4 mb-2",
            ),
        ],
        fluid=True,
    )

    return app


def main() -> None:
    """CLI entrypoint for the dashboard."""
    parser = argparse.ArgumentParser(description="Launch the Inventory Lab KPI Dashboard")
    parser.add_argument(
        "results_dir",
        type=str,
        help="Path to the evaluation results directory",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port to serve the dashboard on (default: 8050)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    app = create_app(args.results_dir)
    _log.info("Starting dashboard on port %d", args.port)
    app.run(debug=args.debug, port=args.port)


if __name__ == "__main__":
    main()
