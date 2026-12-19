from yearscope.thinking import disable_thinking_params, relax_rejected_thinking


class TestDisableThinkingParams:
    def test_leaves_non_reasoning_openai_models_unchanged(self) -> None:
        assert disable_thinking_params("gpt-4o-mini", backend="openai") == {}
        assert disable_thinking_params("gpt-4.1", backend="openai") == {}

    def test_disables_openai_reasoning_that_accepts_none(self) -> None:
        assert disable_thinking_params("gpt-5.4", backend="openai") == {
            "reasoning_effort": "none"
        }

    def test_uses_the_lowest_effort_when_none_is_rejected(self) -> None:
        assert disable_thinking_params("gpt-6-astra", backend="openai") == {
            "reasoning_effort": "low"
        }
        assert disable_thinking_params("gpt-6.1-sol-2026-01-01", backend="openai") == {
            "reasoning_effort": "low"
        }
        assert disable_thinking_params("o1-mini", backend="openai") == {
            "reasoning_effort": "low"
        }

    def test_disables_claude_models_that_accept_disabled(self) -> None:
        assert disable_thinking_params("claude-sonnet-5", backend="anthropic") == {
            "thinking": {"type": "disabled"}
        }
        assert disable_thinking_params(
            "claude-opus-5-20260101", backend="anthropic"
        ) == {"thinking": {"type": "disabled"}}
        assert disable_thinking_params("claude-haiku-5-5", backend="anthropic") == {
            "thinking": {"type": "disabled"}
        }

    def test_omits_thinking_when_claude_is_already_off(self) -> None:
        assert disable_thinking_params("claude-sonnet-4-6", backend="anthropic") == {}
        assert disable_thinking_params(
            "claude-opus-4.5-20251101", backend="anthropic"
        ) == {}

    def test_uses_between_tools_for_sonnet_5_5(self) -> None:
        assert disable_thinking_params("claude-sonnet-5-5", backend="anthropic") == {
            "thinking": {"type": "between_tools"}
        }
        assert disable_thinking_params("claude-sonnet-5.5", backend="anthropic") == {
            "thinking": {"type": "between_tools"}
        }

    def test_lowers_effort_when_claude_cannot_disable_thinking(self) -> None:
        assert disable_thinking_params("claude-opus-5-5", backend="anthropic") == {
            "output_config": {"effort": "low"}
        }
        assert disable_thinking_params("claude-fable-5", backend="anthropic") == {
            "output_config": {"effort": "low"}
        }
        assert disable_thinking_params(
            "claude-mythos-preview", backend="anthropic"
        ) == {"output_config": {"effort": "low"}}

    def test_turns_qwen4_and_ollama_thinking_off(self) -> None:
        assert disable_thinking_params("qwen4:35b-a3b", backend="ollama") == {
            "reasoning_effort": "none"
        }
        assert disable_thinking_params("qwen4:35b-a3b", backend="openai") == {
            "reasoning_effort": "none"
        }


class TestRelaxRejectedThinking:
    def test_drops_an_unsupported_reasoning_parameter(self) -> None:
        adjusted = relax_rejected_thinking(
            {"reasoning_effort": "none", "temperature": 0.2},
            "Unsupported parameter: 'reasoning_effort' is not supported with this model.",
        )
        assert adjusted == {"temperature": 0.2}

    def test_falls_back_when_none_is_rejected(self) -> None:
        adjusted = relax_rejected_thinking(
            {"reasoning_effort": "none"},
            "Invalid value for reasoning_effort: 'none'. Supported values are: 'low', 'medium', 'high'.",
        )
        assert adjusted == {"reasoning_effort": "low"}

    def test_drops_a_rejected_anthropic_thinking_value(self) -> None:
        adjusted = relax_rejected_thinking(
            {"thinking": {"type": "disabled"}, "max_tokens": 8192},
            "thinking.type: disabled is not supported for this model",
        )
        assert adjusted == {"max_tokens": 8192}

    def test_ignores_unrelated_errors(self) -> None:
        assert (
            relax_rejected_thinking(
                {"reasoning_effort": "none"}, "connection failed"
            )
            is None
        )

    def test_does_not_retry_a_rejected_low_effort(self) -> None:
        assert (
            relax_rejected_thinking(
                {"reasoning_effort": "low"},
                "Invalid value: 'low' for reasoning_effort",
            )
            is None
        )
