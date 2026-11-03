# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small private scenario fixtures, never included in the installed package."""
from pathlib import Path

from inventory_lab.config import load_scenario, load_scenario_components

FIXTURE_SCENARIOS = Path(__file__).parent / "fixtures" / "scenarios"
FIXTURE_IDS = {"baseline", "retail_18n_100sku_v1"}


def load_test_scenario(reference, **kwargs):
    if isinstance(reference, str) and reference in FIXTURE_IDS:
        kwargs.setdefault("catalog_root", FIXTURE_SCENARIOS)
    return load_scenario(reference, **kwargs)


def load_test_scenario_components(reference, **kwargs):
    if isinstance(reference, str) and reference in FIXTURE_IDS:
        kwargs.setdefault("catalog_root", FIXTURE_SCENARIOS)
    return load_scenario_components(reference, **kwargs)
