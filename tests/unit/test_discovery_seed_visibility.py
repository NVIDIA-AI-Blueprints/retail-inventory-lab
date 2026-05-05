"""Hidden seed visibility audit tests."""

from __future__ import annotations

from inventory_lab.discovery.seed_visibility import find_seed_id_leaks


def test_find_seed_id_leaks_matches_structured_ints_and_standalone_tokens() -> None:
    value = {
        "seed_id": 2101,
        "text": "candidate saw hidden seed 2202",
        "other": [False, "seed=3303"],
    }

    assert find_seed_id_leaks(value, [2101, 2202, 3303, 4404]) == [2101, 2202, 3303]


def test_find_seed_id_leaks_ignores_hash_path_slug_and_float_digit_runs() -> None:
    value = {
        "hash": "abc2101def",
        "path": "artifacts/discovery/run-2101/candidate_2202/score.json",
        "metric": "mean_total_cost=2101.0",
        "slug": "candidate_3303",
    }

    assert find_seed_id_leaks(value, [2101, 2202, 3303]) == []
