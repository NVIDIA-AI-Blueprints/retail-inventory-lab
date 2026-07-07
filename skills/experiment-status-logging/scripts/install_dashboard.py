#!/usr/bin/env python3
"""Install bundled experiment dashboard templates into a dashboard folder."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import sys


def utc_now() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-dir", default="experiments", help="Dashboard output directory")
    parser.add_argument("--force", action="store_true", help="Overwrite existing HTML templates")
    args = parser.parse_args()

    skill_dir = Path(__file__).resolve().parents[1]
    source_dir = skill_dir / "assets" / "dashboard"
    dashboard_dir = Path(args.dashboard_dir)
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    for source in sorted(source_dir.glob("*.html")):
        name = source.name
        target = dashboard_dir / name
        if target.exists() and not args.force:
            print(f"kept existing {target}")
            continue
        shutil.copy2(source, target)
        print(f"installed {target}")

    registry = dashboard_dir / "registry.json"
    if not registry.exists():
        registry.write_text(
            json.dumps({"updated_at": utc_now(), "experiments": []}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"created {registry}")
    else:
        print(f"kept existing {registry}")

    runs_dir = dashboard_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
