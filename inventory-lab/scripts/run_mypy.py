"""Run mypy against the logical ``inventory_lab`` package.

The project intentionally maps the physical ``src`` directory to the
``inventory_lab`` package through setuptools. Python's editable-install finder
understands that mapping, but mypy discovers modules from filesystem paths and
otherwise treats the package as ``src``. This entrypoint supplies an equivalent
temporary package view without changing the repository layout.

With no arguments the complete ``inventory_lab`` package and the agent-owned
generic treatment worker are checked. The worker imports Inventory Lab's public
API, so this package-aware harness owns that cross-workspace typing boundary.
Optional arguments are forwarded to mypy so phase-specific checks can select
logical packages, modules, or example files while using the same temporary
package view.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _create_package_view(source_root: Path, package_path: Path) -> None:
    """Expose ``source_root`` as ``package_path``, with a portable fallback."""
    try:
        package_path.symlink_to(source_root, target_is_directory=True)
    except OSError:
        shutil.copytree(
            source_root,
            package_path,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )


def main() -> int:
    """Run mypy in the current Python environment and return its exit code."""
    project_root = Path(__file__).resolve().parents[1]
    source_root = project_root / "src"
    if not (source_root / "__init__.py").is_file():
        print(f"inventory_lab source package not found at {source_root}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="inventory-lab-mypy-") as temporary_dir:
        package_root = Path(temporary_dir)
        _create_package_view(source_root, package_root / "inventory_lab")

        env = os.environ.copy()
        existing_mypy_path = env.get("MYPYPATH")
        env["MYPYPATH"] = os.pathsep.join(path for path in (str(package_root), existing_mypy_path) if path)
        if sys.argv[1:]:
            requested = sys.argv[1:]
            if all(
                argument.startswith("inventory_lab.")
                and "/" not in argument
                and argument.endswith(tuple("abcdefghijklmnopqrstuvwxyz0123456789_"))
                for argument in requested
            ):
                checks = [
                    [item for module in requested for item in ("--module", module)]
                ]
            else:
                checks = [requested]
        else:
            worker_path = (
                project_root.parent
                / "agent"
                / "src"
                / "skills"
                / "experiment-workflow"
                / "scripts"
                / "run_treatment.py"
            )
            if not worker_path.is_file():
                print(f"agent treatment worker not found at {worker_path}", file=sys.stderr)
                return 2
            checks = [
                ["--package", "inventory_lab"],
                [str(worker_path)],
            ]

        for mypy_args in checks:
            result = subprocess.run(
                [sys.executable, "-m", "mypy", *mypy_args],
                cwd=project_root,
                env=env,
                check=False,
            )
            if result.returncode != 0:
                return result.returncode
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
