"""Tests for one-shot assistant execution helpers."""

from __future__ import annotations

from inventory_lab_assistant.frontends import oneshot


def test_final_message_text_extracts_last_assistant_message() -> None:
    """final_message_text returns the final assistant response."""
    result = {
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "first"},
            {"role": "assistant", "content": [{"type": "text", "text": "second"}]},
        ]
    }

    assert oneshot.final_message_text(result) == "second"


def test_final_message_text_handles_missing_messages() -> None:
    """final_message_text returns empty text for unexpected results."""
    assert oneshot.final_message_text({}) == ""
    assert oneshot.final_message_text(object()) == ""
