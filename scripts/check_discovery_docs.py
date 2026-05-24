"""Discovery documentation hygiene checks.

This script enforces the discovery-subsystem documentation contract: the core
docs, configs, and modules that the discovery surface depends on must exist and
must reference each other consistently, and retired pre-discovery namespaces
must not leak back into source, configs, tests, scripts, docs, or skills.

It is intentionally narrow: it is not a substitute for full tests or human
review. It originated as the Phase 0 closeout linter and is retained as an
ongoing guardrail for the discovery docs and retired-token surface.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = [
    "PLAN.md",
    "README.md",
    "docs/README.md",
    "docs/config_schema.md",
    "docs/discovery_operations.md",
    "docs/researcher_ui_contract.md",
    "docs/algorithmic-discovery/discovery-subsystem.md",
    "docs/future-work.md",
    "configs/discovery",
    "configs/discovery/baseline.yaml",
    "configs/discovery/seeds/search_v1.yaml",
    "configs/discovery/seeds/validation_v1.yaml",
    "configs/discovery/seeds/hidden_promotion_v1.yaml",
    "configs/networks/test_structure_1/README.md",
    "src/inventory_lab/config/discovery.py",
]

REQUIRED_TOKENS = {
    "PLAN.md": [
        "docs/algorithmic-discovery/discovery-subsystem.md",
        "scripts/check_discovery_docs.py",
        "src/inventory_lab/config/discovery.py",
        "configs/discovery/seeds/",
    ],
    "README.md": [
        "configs/discovery/",
        "artifacts/discovery",
        "discover-evaluate",
        "Discovery Loop Console",
        "Manual UI smoke evidence",
        "ui_launches/<launch_id>",
        "Discovery smoke",
        "TS1 search",
        "Trainable/checkpoint search",
        "Promotion review",
        "non-ranking",
    ],
    "docs/config_schema.md": [
        "DiscoveryConfig",
        "BaselineEvidencePack",
        "candidate_context_role",
        "configs/discovery/seeds/search_v1.yaml",
        "Gate budgets must define timeout and memory behavior",
    ],
    "docs/discovery_operations.md": [
        "## Discovery Loop Console Operations",
        "### Artifact-Grounded Prerequisites",
        "### Audit And Runner Lifecycle",
        "### Cancellation, Resume, And Dashboard Services",
        "### Redaction And Failure Triage",
        "### Discovery Smoke",
        "### TS1 Search",
        "### Trainable/Checkpoint Search",
        "### Promotion Review",
        "ranking-eligible baseline evidence",
        "non-ranking wiring evidence",
    ],
    "docs/researcher_ui_contract.md": [
        "baseline/baseline_evidence_pack.json",
        "Discovery Loop Console",
        "Step readiness is artifact-grounded",
        "ui_launch_latest_state",
        "service_health",
        "ui_human_decision_confirmation",
        "ranking_eligible",
        "candidate_context_role",
    ],
    "docs/algorithmic-discovery/discovery-subsystem.md": [
        "## Execution Isolation",
        "### Common Random Numbers",
        "Phase 1 default evaluator budgets",
        "uv run python scripts/check_discovery_docs.py",
    ],
}

RETIRED_TOKENS = [
    "configs/evolution/",
    "src/inventory_lab/evolution/",
    "artifacts/evolution/",
    "evolve-evaluate",
]

NO_RETIRED_TOKEN_TARGETS = [
    "README.md",
    "docs/README.md",
    "docs/config_schema.md",
    "src",
    "configs",
    "tests",
    "scripts",
    "docs",
    ".cursor/skills",
]

ALLOWED_RETIRED_TOKEN_FILES = {
    "scripts/check_discovery_docs.py",
    "docs/algorithmic-discovery/discovery-subsystem.md",
    ".cursor/skills/code-review/SKILL.md",
}

DOC_AUTHORITY_TARGETS = [
    "README.md",
    "docs/discovery_operations.md",
    "docs/researcher_ui_contract.md",
]

FORBIDDEN_DOC_CLAIMS = [
    "UI can approve candidates",
    "UI approves candidates",
    "dashboard launches establish promotion readiness",
    "UI audits establish promotion readiness",
    "audit records establish promotion readiness",
    "unattended automation can accept a champion",
    "unattended automation may accept a champion",
    "captured stdout is promotion-selection truth",
    "the UI may hide blockers",
    "the UI can hide blockers",
]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _iter_text_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return [
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix in {".md", ".py", ".yaml", ".yml", ".txt"}
    ]


def main() -> int:
    failures: list[str] = []

    for relative in REQUIRED_PATHS:
        path = ROOT / relative
        if not path.exists():
            failures.append(f"missing required path: {relative}")

    for relative, tokens in REQUIRED_TOKENS.items():
        path = ROOT / relative
        if not path.exists():
            continue
        text = _read_text(path)
        for token in tokens:
            if token not in text:
                failures.append(f"{relative} is missing required token: {token}")

    for relative in NO_RETIRED_TOKEN_TARGETS:
        path = ROOT / relative
        if not path.exists():
            continue
        for text_file in _iter_text_files(path):
            if text_file.relative_to(ROOT).as_posix() in ALLOWED_RETIRED_TOKEN_FILES:
                continue
            text = _read_text(text_file)
            for token in RETIRED_TOKENS:
                if token in text:
                    failures.append(
                        f"{text_file.relative_to(ROOT)} contains retired "
                        f"implementation token: {token}"
                    )

    for relative in DOC_AUTHORITY_TARGETS:
        path = ROOT / relative
        if not path.exists():
            continue
        text = _read_text(path)
        lowered = text.lower()
        for claim in FORBIDDEN_DOC_CLAIMS:
            if claim.lower() in lowered:
                failures.append(f"{relative} contains forbidden UI authority claim: {claim}")

    if failures:
        print("Discovery doc checks failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("Discovery doc checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
