"""Tests for HypothesisGenerator — history-aware hypothesis generation."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from app.alpha_research.hypothesis_generator import (
    GeneratedHypothesis,
    HypothesisContext,
    HypothesisGenerator,
)


def _make_context(round_idx: int = 0, rank_ic: float = 0.03) -> HypothesisContext:
    return HypothesisContext(
        hypothesis=f"Hypothesis for round {round_idx}",
        factor_names=[f"factor_{round_idx}_a", f"factor_{round_idx}_b"],
        rank_ic=rank_ic,
        ic_ir=0.3,
        feedback="Performance was mediocre.",
        phase="original",
        round_idx=round_idx,
    )


class TestHypothesisGeneratorFallback:
    def test_fallback_with_no_client(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        result = gen.generate(
            research_direction="Momentum and trend following",
            history=[],
            phase="original",
        )
        assert isinstance(result, GeneratedHypothesis)
        assert result.hypothesis
        assert result.concise_observation
        assert result.concise_justification

    def test_fallback_returns_valid_fields(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        result = gen._fallback("Volume and liquidity signals", "original")
        assert isinstance(result, GeneratedHypothesis)
        assert isinstance(result.hypothesis, str)
        assert isinstance(result.concise_observation, str)
        assert isinstance(result.concise_justification, str)
        assert isinstance(result.concise_knowledge, str)
        assert isinstance(result.concise_specification, str)

    def test_fallback_different_phases(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        for phase in ("original", "mutation", "crossover"):
            result = gen._fallback("test direction", phase)
            assert result.hypothesis, f"Empty hypothesis for phase={phase}"


class TestHistoryTruncation:
    def test_history_truncated_to_max_rounds(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None, max_history_rounds=6)
        history = [_make_context(i) for i in range(10)]
        # _build_prompt should truncate to last 6
        system_prompt, user_prompt = gen._build_prompt(
            direction="Test direction",
            history=history,
            phase="mutation",
            parent_hypothesis="Parent hypothesis",
        )
        # The prompt should mention last 6 rounds, not all 10
        # Count round references — check that rounds 0-3 are not in the prompt
        # Round 9 should be present (most recent)
        assert "Hypothesis for round 9" in user_prompt
        # Round 0 should NOT be present (was truncated)
        assert "Hypothesis for round 0" not in user_prompt

    def test_history_shorter_than_max_keeps_all(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None, max_history_rounds=6)
        history = [_make_context(i) for i in range(3)]
        _, user_prompt = gen._build_prompt(
            direction="Test",
            history=history,
            phase="original",
            parent_hypothesis="",
        )
        for i in range(3):
            assert f"Hypothesis for round {i}" in user_prompt


class TestPromptBuilding:
    def test_prompt_includes_direction(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        direction = "Volatility and risk regime factors"
        _, user_prompt = gen._build_prompt(
            direction=direction,
            history=[],
            phase="original",
            parent_hypothesis="",
        )
        assert direction in user_prompt

    def test_prompt_includes_history_entries(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        history = [_make_context(0, rank_ic=0.05), _make_context(1, rank_ic=0.02)]
        _, user_prompt = gen._build_prompt(
            direction="Test",
            history=history,
            phase="mutation",
            parent_hypothesis="Parent hyp",
        )
        assert "Hypothesis for round 0" in user_prompt
        assert "Hypothesis for round 1" in user_prompt

    def test_system_prompt_is_nonempty(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        system_prompt, _ = gen._build_prompt("direction", [], "original", "")
        assert len(system_prompt) > 10

    def test_prompt_includes_parent_for_mutation(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        _, user_prompt = gen._build_prompt(
            direction="Test",
            history=[],
            phase="mutation",
            parent_hypothesis="Parent: price momentum works",
        )
        assert "Parent: price momentum works" in user_prompt


class TestParseResponse:
    def test_parse_valid_json(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        raw = json.dumps({
            "hypothesis": "Stocks with high volume reversal tend to underperform",
            "concise_observation": "Volume spikes often precede reversals",
            "concise_justification": "Market microstructure suggests informed trading",
            "concise_knowledge": "Price-volume divergence is a known signal",
            "concise_specification": "Use 5-day volume / 20-day MA > 2",
        })
        result = gen._parse_response(raw)
        assert result is not None
        assert result.hypothesis == "Stocks with high volume reversal tend to underperform"
        assert result.concise_observation

    def test_parse_json_in_markdown_block(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        raw = """Here is the hypothesis:

```json
{
    "hypothesis": "Volume momentum predicts returns",
    "concise_observation": "Rising volume precedes price moves",
    "concise_justification": "Informed traders act before price discovery",
    "concise_knowledge": "Volume-price relationship in A-shares",
    "concise_specification": "volume_ratio > 1.5 with positive price change"
}
```
"""
        result = gen._parse_response(raw)
        assert result is not None
        assert "Volume momentum" in result.hypothesis

    def test_parse_missing_json_returns_none(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        raw = "Sorry, I cannot generate a hypothesis right now."
        result = gen._parse_response(raw)
        assert result is None

    def test_parse_partial_json_returns_none_or_fallback(self) -> None:
        gen = HypothesisGenerator(anthropic_client=None)
        raw = '{"hypothesis": "incomplete"}'  # missing required fields
        result = gen._parse_response(raw)
        # Either None or a result with defaults — should not raise
        assert result is None or isinstance(result, GeneratedHypothesis)


class TestGenerateWithLLM:
    def test_generate_with_mock_client_success(self) -> None:
        mock_client = MagicMock()
        response_json = json.dumps({
            "hypothesis": "High-volume breakout predicts continuation",
            "concise_observation": "Volume spikes mark institutional accumulation",
            "concise_justification": "Informed buying creates price momentum",
            "concise_knowledge": "A-share volume patterns differ from US markets",
            "concise_specification": "volume>2x MA20 AND close>MA20",
        })
        mock_msg = MagicMock()
        mock_msg.content = [MagicMock(text=response_json)]
        mock_client.messages.create.return_value = mock_msg

        gen = HypothesisGenerator(mock_client, max_history_rounds=6)
        result = gen.generate(
            research_direction="Volume and liquidity",
            history=[_make_context(0)],
            phase="original",
        )
        assert isinstance(result, GeneratedHypothesis)
        assert "breakout" in result.hypothesis.lower()

    def test_generate_falls_back_on_llm_error(self) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = RuntimeError("API unavailable")

        gen = HypothesisGenerator(mock_client)
        result = gen.generate(
            research_direction="Momentum",
            history=[],
            phase="original",
        )
        assert isinstance(result, GeneratedHypothesis)
        assert result.hypothesis  # fallback has content
