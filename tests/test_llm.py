from types import SimpleNamespace

import pytest

from yearly_review.llm import (
    LanguageModel,
    build_request_params,
    open_language_model,
)


class TestBuildRequestParams:
    def test_disables_thinking_by_default(self) -> None:
        assert build_request_params() == {
            "reasoning_effort": "none",
            "drop_params": True,
        }

    def test_merges_session_params(self) -> None:
        params = build_request_params(
            {
                "reasoning_effort": "minimal",
                "temperature": 0.2,
                "extra_body": {"think": False},
            }
        )
        assert params == {
            "reasoning_effort": "minimal",
            "drop_params": True,
            "temperature": 0.2,
            "extra_body": {"think": False},
        }

    def test_removes_default_when_set_to_none(self) -> None:
        params = build_request_params({"reasoning_effort": None})
        assert params == {"drop_params": True}

    def test_rejects_reserved_params(self) -> None:
        with pytest.raises(ValueError, match="cannot be overridden"):
            build_request_params({"model": "other"})
        with pytest.raises(ValueError, match="cannot be overridden"):
            build_request_params({"messages": []})

    def test_rejects_streaming(self) -> None:
        with pytest.raises(ValueError, match="streaming is not supported"):
            build_request_params({"stream": True})


class TestOpenLanguageModel:
    def test_disables_thinking_by_default(self) -> None:
        lm = open_language_model("ollama/qwen3:8b")
        assert lm.model == "ollama/qwen3:8b"
        assert lm.request_params() == {
            "reasoning_effort": "none",
            "drop_params": True,
        }

    def test_rejects_blank_model(self) -> None:
        with pytest.raises(ValueError, match="non-empty string"):
            open_language_model("  ")


class TestLanguageModelComplete:
    def test_sends_messages_and_request_params(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, object]] = []

        def fake_completion(**kwargs: object) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="  done \n"))]
            )

        monkeypatch.setattr("yearly_review.llm.litellm.completion", fake_completion)
        lm = LanguageModel("ollama/qwen3:8b", params={"temperature": 0.2})

        result = lm.complete(system="Be faithful.", user="Jan notes")

        assert result == "done"
        assert calls == [
            {
                "model": "ollama/qwen3:8b",
                "messages": [
                    {"role": "system", "content": "Be faithful."},
                    {"role": "user", "content": "Jan notes"},
                ],
                "reasoning_effort": "none",
                "drop_params": True,
                "temperature": 0.2,
            }
        ]

    def test_rejects_empty_choices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "yearly_review.llm.litellm.completion",
            lambda **kwargs: SimpleNamespace(choices=[]),
        )
        lm = LanguageModel("openai/gpt-4o-mini")

        with pytest.raises(ValueError, match="no choices"):
            lm.complete(system="sys", user="usr")

    def test_rejects_blank_content(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "yearly_review.llm.litellm.completion",
            lambda **kwargs: SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=" \n"))]
            ),
        )
        lm = LanguageModel("openai/gpt-4o-mini")

        with pytest.raises(ValueError, match="empty content"):
            lm.complete(system="sys", user="usr")
