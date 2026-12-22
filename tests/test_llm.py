from types import SimpleNamespace
from typing import Self

import pytest

from yearscope.llm import (
    DEFAULT_OLLAMA_BASE_URL,
    LanguageModel,
    ModelTarget,
    build_request_params,
    resolve_model_target,
)


class _AnthropicStream:
    def __init__(
        self,
        parts: list[str],
        *,
        tokens: int | None,
        thinking: list[str] | None = None,
    ) -> None:
        self._parts = parts
        self._tokens = tokens
        self._thinking = thinking or []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def __iter__(self) -> object:
        if self._thinking:
            yield SimpleNamespace(
                type="content_block_start",
                content_block=SimpleNamespace(type="thinking"),
            )
        for piece in self._thinking:
            yield SimpleNamespace(type="thinking", thinking=piece)
        for piece in self._parts:
            yield SimpleNamespace(type="text", text=piece)

    def get_final_message(self) -> SimpleNamespace:
        return SimpleNamespace(
            usage=None
            if self._tokens is None
            else SimpleNamespace(output_tokens=self._tokens),
            content=[SimpleNamespace(type="text", text="".join(self._parts))],
        )


class _TextSink:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def __call__(self, text: str) -> None:
        self.parts.append(text)

    def reset(self) -> None:
        self.parts.clear()


def _response(content: object, *, tokens: int | None = None) -> list[SimpleNamespace]:
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=content))],
            usage=None,
        )
    ]
    if tokens is not None:
        chunks.append(
            SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(completion_tokens=tokens),
            )
        )
    return chunks


def _patch_openai(
    monkeypatch: pytest.MonkeyPatch, response: object
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    constructed: list[dict[str, object]] = []
    calls: list[dict[str, object]] = []

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            constructed.append(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return response

        def __enter__(self) -> Self:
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
        with pytest.raises(ValueError, match="cannot be overridden"):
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
        ) == ModelTarget("claude-sonnet-5", "https://api.anthropic.com", "anthropic")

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
                "stream": True,
                "stream_options": {"include_usage": True},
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
        assert calls[0]["stream"] is True
        assert "stream_options" not in calls[0]
        assert calls[0]["extra_body"] == {"think": False}

    def test_forwards_vendor_params_through_extra_body(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        _, calls = _patch_openai(monkeypatch, _response("done"))
        lm = LanguageModel(
            "ollama/qwen3:8b",
            params={"temperature": 0.2, "thinking_effort": "low"},
        )

        assert lm.complete(system="sys", user="usr") == "done"
        assert calls[0]["temperature"] == 0.2
        assert "thinking_effort" not in calls[0]
        assert calls[0]["extra_body"] == {"thinking_effort": "low"}

    def test_merges_vendor_params_into_extra_body(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        _, calls = _patch_openai(monkeypatch, _response("done"))
        lm = LanguageModel(
            "ollama/qwen3:8b",
            params={
                "thinking_effort": "low",
                "extra_body": {"think": False, "thinking_effort": "high"},
            },
        )

        assert lm.complete(system="sys", user="usr") == "done"
        assert calls[0]["extra_body"] == {
            "think": False,
            "thinking_effort": "high",
        }

    def test_rejects_vendor_params_when_extra_body_is_not_a_mapping(self) -> None:
        lm = LanguageModel(
            "ollama/qwen3:8b",
            params={"thinking_effort": "low", "extra_body": ["nope"]},
        )

        with pytest.raises(ValueError, match="extra_body must be a mapping"):
            lm.complete(system="sys", user="usr")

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

    def test_sends_an_anthropic_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        constructed: list[dict[str, object]] = []
        calls: list[dict[str, object]] = []

        class FakeClient:
            def __init__(self, **kwargs: object) -> None:
                constructed.append(kwargs)
                self.messages = SimpleNamespace(stream=self._stream)

            def _stream(self, **kwargs: object) -> object:
                calls.append(kwargs)
                return _AnthropicStream(["  done "], tokens=1)

            def __enter__(self) -> Self:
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

            def __enter__(self) -> Self:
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
        _patch_openai(monkeypatch, [SimpleNamespace(choices=[], usage=None)])
        lm = LanguageModel("gpt-4o-mini")

        with pytest.raises(ValueError, match="no choices"):
            lm.complete(system="sys", user="usr")

    def test_rejects_blank_content(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_openai(monkeypatch, _response(" \n"))
        lm = LanguageModel("gpt-4o-mini")

        with pytest.raises(ValueError, match="empty content"):
            lm.complete(system="sys", user="usr")

    def test_collects_a_stream_and_reports_tokens(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_openai(
            monkeypatch,
            [
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="sum"))],
                    usage=None,
                ),
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="mary"))],
                    usage=None,
                ),
                SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(completion_tokens=2),
                ),
            ],
        )
        seen: list[tuple[int, int | None]] = []
        lm = LanguageModel(
            "gpt-4o-mini",
            on_progress=lambda *, chars, tokens, thinking=False: seen.append(
                (chars, tokens)
            ),
        )

        assert lm.complete(system="sys", user="usr") == "summary"
        assert seen == [(3, None), (7, None), (7, 2)]
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "summary" not in captured.err

    def test_resets_text_from_a_failed_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from openai import OpenAIError

        class Recorder:
            def __init__(self) -> None:
                self.parts: list[str] = []
                self.resets = 0

            def __call__(self, text: str) -> None:
                self.parts.append(text)

            def reset(self) -> None:
                self.resets += 1
                self.parts.clear()

        class FlakyStream:
            def __iter__(self) -> object:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="nope"))],
                    usage=None,
                )
                raise OpenAIError("Unsupported parameter: stream_options")

        calls = 0

        class FakeClient:
            def __init__(self, **kwargs: object) -> None:
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs: object) -> object:
                nonlocal calls
                calls += 1
                if calls == 1:
                    return FlakyStream()
                return _response("done")

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr("yearscope.llm.OpenAI", FakeClient)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        recorder = Recorder()
        lm = LanguageModel("custom-model", on_text=recorder)

        assert lm.complete(system="sys", user="usr") == "done"
        assert recorder.resets == 2
        assert recorder.parts == ["done"]

    def test_retries_without_rejected_stream_options(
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
                if "stream_options" in kwargs:
                    raise OpenAIError("Unsupported parameter: stream_options")
                return _response("done", tokens=1)

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr("yearscope.llm.OpenAI", FakeClient)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        seen: list[tuple[int, int | None]] = []
        lm = LanguageModel(
            "custom-model",
            on_progress=lambda *, chars, tokens, thinking=False: seen.append(
                (chars, tokens)
            ),
        )

        assert lm.complete(system="sys", user="usr") == "done"
        assert "stream_options" in calls[0]
        assert "stream_options" not in calls[1]
        assert seen[-1] == (4, 1)

    def test_reports_anthropic_stream_tokens(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeClient:
            def __init__(self, **kwargs: object) -> None:
                self.messages = SimpleNamespace(stream=self._stream)

            def _stream(self, **kwargs: object) -> _AnthropicStream:
                return _AnthropicStream(["do", "ne"], tokens=2)

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr("yearscope.llm.Anthropic", FakeClient)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        seen: list[tuple[int, int | None]] = []
        lm = LanguageModel(
            "anthropic/claude-sonnet-5",
            on_progress=lambda *, chars, tokens, thinking=False: seen.append(
                (chars, tokens)
            ),
        )

        assert lm.complete(system="sys", user="usr") == "done"
        assert seen == [(2, None), (4, None), (4, 2)]

    def test_reports_streamed_reasoning_before_the_answer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_openai(
            monkeypatch,
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                reasoning="think",
                                reasoning_content="longer",
                            )
                        )
                    ],
                    usage=None,
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content="done", reasoning_content="again"
                            )
                        )
                    ],
                    usage=None,
                ),
            ],
        )
        seen: list[tuple[int, int | None, bool]] = []
        written = _TextSink()
        lm = LanguageModel(
            "gpt-4o-mini",
            on_progress=lambda *, chars, tokens, thinking=False: seen.append(
                (chars, tokens, thinking)
            ),
            on_text=written,
        )

        assert lm.complete(system="sys", user="usr") == "done"
        assert seen == [(5, None, True), (10, None, True), (4, None, False)]
        assert written.parts == ["done"]

    def test_reports_anthropic_thinking_before_the_answer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeClient:
            def __init__(self, **kwargs: object) -> None:
                self.messages = SimpleNamespace(stream=self._stream)

            def _stream(self, **kwargs: object) -> _AnthropicStream:
                return _AnthropicStream(["done"], tokens=1, thinking=["hmm"])

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr("yearscope.llm.Anthropic", FakeClient)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        seen: list[tuple[int, int | None, bool]] = []
        written = _TextSink()
        lm = LanguageModel(
            "anthropic/claude-sonnet-5",
            on_progress=lambda *, chars, tokens, thinking=False: seen.append(
                (chars, tokens, thinking)
            ),
            on_text=written,
        )

        assert lm.complete(system="sys", user="usr") == "done"
        assert seen == [
            (0, None, True),
            (3, None, True),
            (4, None, False),
            (4, 1, False),
        ]
        assert written.parts == ["done"]
