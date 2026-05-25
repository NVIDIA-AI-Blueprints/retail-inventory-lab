"""Hidden seed visibility audit tests."""

from __future__ import annotations

from inventory_lab.discovery.seed_visibility import find_seed_id_leaks, redact_seed_id_tokens


def test_find_seed_id_leaks_matches_structured_ints_and_standalone_tokens() -> None:
    value = {
        "seed_id": 2101,
        "text": "candidate saw hidden seed 2202",
        "other": [False, "seed=3303"],
    }

    assert find_seed_id_leaks(value, [2101, 2202, 3303, 4404]) == [2101, 2202, 3303]


def test_find_seed_id_leaks_rejects_separator_delimited_path_slug_and_query_tokens() -> None:
    value = {
        "hash": "abc2101def",
        "path": "artifacts/discovery/hidden_promotion/run-2101/candidate_2202/score.json",
        "metric": "mean_total_cost=2101.0",
        "slug": "candidate_3303",
        "query": "seed=4404",
    }

    assert find_seed_id_leaks(value, [2101, 2202, 3303, 4404]) == [2101, 2202, 3303, 4404]


def test_find_seed_id_leaks_ignores_explicit_hash_fields_and_float_digit_runs() -> None:
    value = {
        "hash": "abc2101def",
        "prompt_hash": "2202abcd",
        "metric": "mean_total_cost=3303.0",
        "metadata": {"file_hash": "4404abcd"},
    }

    assert find_seed_id_leaks(value, [2101, 2202, 3303, 4404]) == []


def test_redact_seed_id_tokens_uses_same_standalone_matching_rules() -> None:
    text = "candidate saw 2101 but hash abc2101def, path hidden_2202, float 3303.5 and token 4404."

    redacted = redact_seed_id_tokens(text, [2101, 2202, 3303, 4404])

    assert "candidate saw 2101" not in redacted
    assert "4404" not in redacted
    assert "abc2101def" in redacted
    assert "hidden_2202" not in redacted
    assert "3303.5" in redacted
    assert redacted.count("[REDACTED_HIDDEN_PROMOTION_SEED]") == 3
