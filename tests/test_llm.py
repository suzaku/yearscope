from types import SimpleNamespace

import pytest

from yearscope.llm import (
    DEFAULT_OLLAMA_BASE_URL,
    LanguageModel,
    ModelTarget,
    build_request_params,
    resolve_model_target,
)


def _response(content: object) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _patch_openai(
    monkeypatch: pytest.MonkeyPatch, response: object
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    constructed: list[dict[str, object]] = []
    calls: list[dict[str, object]] = []

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            constructed.append(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return response

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("yearscope.llm.OpenAI", FakeClient)
    return constructed, calls


class TestBuildRequestParams:
    def test_starts_empty(self) -> None:
        assert build_request_params() == {}

    def test_copies_session_params(self) -> None:
        params = build_request_params(
            {"temperature": 0.2, "extra_body": {"think": False}}
        )
        assert params == {"temperature": 0.2, "extra_body": {"think": False}}

    def test_omits_none_values(self) -> None:
        assert build_request_params({"temperature": None, "top_p": 1}) == {"top_p": 1}

    def test_rejects_reserved_params(self) -> None:
        with pytest.raises(ValueError, match="cannot be overridden"):
            build_request_params({"model": "other"})
        with pytest.raises(ValueError, match="cannot be overridden"):
            build_request_params({"messages": []})

    def test_rejects_streaming(self) -> None:
        with pytest.raises(ValueError, match="streaming is not supported"):
            build_request_params({"stream": True})


class TestResolveModelTarget:
    def test_keeps_a_plain_model(self) -> None:
        assert resolve_model_target("gpt-4o-mini") == ModelTarget(
            "gpt-4o-mini", None, "openai"
        )

    def test_treats_an_ollama_port_as_ollama(self) -> None:
        assert resolve_model_target("qwen3:8b", " http://localhost:11434/v1 ") == (
            ModelTarget("qwen3:8b", "http://localhost:11434/v1", "ollama")
        )

    def test_ollama_prefix_uses_the_local_server(self) -> None:
        assert resolve_model_target(" ollama/qwen4:35b-a3b ") == ModelTarget(
            "qwen4:35b-a3b", DEFAULT_OLLAMA_BASE_URL, "ollama"
        )

    def test_explicit_base_url_overrides_the_ollama_default(self) -> None:
        assert resolve_model_target(
            "ollama/qwen4:35b-a3b", "http://192.168.1.9:11434/v1"
        ) == ModelTarget("qwen4:35b-a3b", "http://192.168.1.9:11434/v1", "ollama")

    def test_anthropic_prefix_uses_the_messages_api(self) -> None:
        assert resolve_model_target("anthropic/claude-sonnet-5") == ModelTarget(
            "claude-sonnet-5", None, "anthropic"
        )

    def test_strips_v1_from_an_anthropic_base_url(self) -> None:
        assert resolve_model_target(
            "claude-sonnet-5", "https://api.anthropic.com/v1/"
        ) == ModelTarget(
            "claude-sonnet-5", "https://api.anthropic.com", "anthropic"
        )

    def test_rejects_a_blank_ollama_name(self) -> None:
        with pytest.raises(ValueError, match="ollama model name"):
            resolve_model_target("ollama/")

    def test_rejects_a_blank_anthropic_name(self) -> None:
        with pytest.raises(ValueError, match="anthropic model name"):
            resolve_model_target("anthropic/")


class TestLanguageModel:
    def test_rejects_blank_model(self) -> None:
        with pytest.raises(ValueError, match="non-empty string"):
            LanguageModel("  ")

    def test_rejects_blank_ollama_model(self) -> None:
        with pytest.raises(ValueError, match="ollama model name"):
            LanguageModel("ollama/")


class TestLanguageModelComplete:
    def test_sends_messages_and_request_params(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        constructed, calls = _patch_openai(monkeypatch, _response("  done \n"))
        lm = LanguageModel("gpt-4o-mini", params={"temperature": 0.2})

        result = lm.complete(system="Be faithful.", user="Jan notes")

        assert result == "done"
        assert constructed == [{"api_key": "sk-test"}]
        assert calls == [
            {
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": "Be faithful."},
                    {"role": "user", "content": "Jan notes"},
                ],
                "temperature": 0.2,
            }
        ]

    def test_sends_a_local_ollama_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        constructed, calls = _patch_openai(monkeypatch, _response("done"))
        lm = LanguageModel("ollama/qwen3:8b", params={"extra_body": {"think": False}})

        assert lm.complete(system="sys", user="usr") == "done"
        assert constructed == [
            {"base_url": DEFAULT_OLLAMA_BASE_URL, "api_key": "ollama"}
        ]
        assert calls[0]["model"] == "qwen3:8b"
        assert calls[0]["reasoning_effort"] == "none"
        assert calls[0]["extra_body"] == {"think": False}

    def test_uses_an_explicit_base_url_without_a_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        constructed, calls = _patch_openai(monkeypatch, _response("done"))
        lm = LanguageModel("qwen3:8b", base_url="http://127.0.0.1:11434/v1")

        assert lm.complete(system="sys", user="usr") == "done"
        assert constructed == [
            {"base_url": "http://127.0.0.1:11434/v1", "api_key": "ollama"}
        ]
        assert calls[0]["model"] == "qwen3:8b"
        assert calls[0]["reasoning_effort"] == "none"

    def test_turns_qwen4_thinking_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        _, calls = _patch_openai(monkeypatch, _response("done"))
        lm = LanguageModel("ollama/qwen4:35b-a3b")

        assert lm.complete(system="sys", user="usr") == "done"
        assert calls[0]["model"] == "qwen4:35b-a3b"
        assert calls[0]["reasoning_effort"] == "none"

    def test_overrides_the_default_thinking_control(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _, calls = _patch_openai(monkeypatch, _response("done"))
        lm = LanguageModel("gpt-5.4", params={"reasoning_effort": "high"})

        assert lm.complete(system="sys", user="usr") == "done"
        assert calls[0]["reasoning_effort"] == "high"

    def test_retries_without_a_rejected_reasoning_parameter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from openai import OpenAIError

        calls: list[dict[str, object]] = []

        class FakeClient:
            def __init__(self, **kwargs: object) -> None:
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs: object) -> object:
                calls.append(kwargs)
                if "reasoning_effort" in kwargs:
                    raise OpenAIError(
                        "Unsupported parameter: 'reasoning_effort' is not "
                        "supported with this model."
                    )
                return _response("done")

            def __enter__(self) -> "FakeClient":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr("yearscope.llm.OpenAI", FakeClient)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        lm = LanguageModel("custom-model")

        assert lm.complete(system="sys", user="usr") == "done"
        assert "reasoning_effort" in calls[0]
        assert "reasoning_effort" not in calls[1]

    def test_disables_anthropic_thinking(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        constructed: list[dict[str, object]] = []
        calls: list[dict[str, object]] = []

        class FakeClient:
            def __init__(self, **kwargs: object) -> None:
                constructed.append(kwargs)
                self.messages = SimpleNamespace(create=self._create)

            def _create(self, **kwargs: object) -> object:
                calls.append(kwargs)
                return SimpleNamespace(
                    content=[
                        SimpleNamespace(type="thinking", text="hidden"),
                        SimpleNamespace(type="text", text="  done "),
                    ]
                )

            def __enter__(self) -> "FakeClient":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr("yearscope.llm.Anthropic", FakeClient)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        lm = LanguageModel("anthropic/claude-sonnet-5")

        assert lm.complete(system="Be faithful.", user="Jan notes") == "done"
        assert constructed == [{"api_key": "sk-ant-test"}]
        assert calls == [
            {
                "model": "claude-sonnet-5",
                "system": "Be faithful.",
                "messages": [{"role": "user", "content": "Jan notes"}],
                "max_tokens": 8192,
                "thinking": {"type": "disabled"},
            }
        ]

    def test_reports_a_missing_anthropic_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        lm = LanguageModel("anthropic/claude-sonnet-4-6")

        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            lm.complete(system="sys", user="usr")

    def test_reports_missing_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
        lm = LanguageModel("gpt-4o-mini")

        with pytest.raises(ValueError, match="Missing credentials"):
            lm.complete(system="sys", user="usr")

    def test_wraps_api_errors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from openai import OpenAIError

        class FakeClient:
            def __init__(self, **kwargs: object) -> None:
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs: object) -> object:
                raise OpenAIError("connection failed")

            def __enter__(self) -> "FakeClient":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr("yearscope.llm.OpenAI", FakeClient)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        lm = LanguageModel("gpt-4o-mini")

        with pytest.raises(ValueError, match="connection failed"):
            lm.complete(system="sys", user="usr")

    def test_rejects_empty_choices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_openai(monkeypatch, SimpleNamespace(choices=[]))
        lm = LanguageModel("gpt-4o-mini")

        with pytest.raises(ValueError, match="no choices"):
            lm.complete(system="sys", user="usr")

    def test_rejects_blank_content(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_openai(monkeypatch, _response(" \n"))
        lm = LanguageModel("gpt-4o-mini")

        with pytest.raises(ValueError, match="empty content"):
            lm.complete(system="sys", user="usr")
