"""Every system message reaches Anthropic's single ``system`` parameter.

Anthropic takes one top-level system prompt, so the adapter folds OpenAI-format system messages
into it. ``summarize_messages`` returns the system prompt followed by a system-role summary;
each one must survive the fold, rather than the later one replacing the earlier.
"""

from unittest.mock import MagicMock

import pytest

pytest.importorskip("anthropic")

from aimu.models.providers.anthropic import AnthropicClient  # noqa: E402

SUMMARIZED = [
    {"role": "system", "content": "You are a research assistant."},
    {"role": "system", "content": "Summary of earlier conversation:\nThe user asked about R21."},
    {"role": "user", "content": "What did we find?"},
]


def _adapt(messages, *, cache_prompt=False):
    return AnthropicClient._openai_messages_to_anthropic(MagicMock(cache_prompt=cache_prompt), messages)


def test_summary_does_not_replace_the_system_prompt():
    system, _ = _adapt(SUMMARIZED)
    assert system == "You are a research assistant.\n\nSummary of earlier conversation:\nThe user asked about R21."


def test_cached_system_carries_every_system_message_in_one_block():
    system, _ = _adapt(SUMMARIZED, cache_prompt=True)
    assert len(system) == 1
    assert "You are a research assistant." in system[0]["text"]
    assert "The user asked about R21." in system[0]["text"]


def test_empty_system_message_adds_no_separator():
    system, _ = _adapt([{"role": "system", "content": "Sys"}, {"role": "system", "content": ""}])
    assert system == "Sys"
