"""OpenAI-compatible and Anthropic clients for single-turn text completions."""

import inspect
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Protocol

from anthropic import Anthropic, AnthropicError
from openai import OpenAI, OpenAIError
from openai.resources.chat.completions import Completions

_RESERVED_PARAMS = frozenset({"model", "messages", "system", "stream"})
_OLLAMA_PREFIX = "ollama/"
_ANTHROPIC_PREFIX = "anthropic/"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
_LOCAL_API_KEY = "ollama"
_ANTHROPIC_MAX_TOKENS = 8192
_ANTHROPIC_PARAMS = frozenset(
    {
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "thinking",
        "stop_sequences",
        "output_config",
        "metadata",
        "service_tier",
        "extra_body",
        "extra_headers",
        "extra_query",
        "timeout",
    }
)


class CompletesPrompt(Protocol):
    def complete(self, *, system: str, user: str) -> str:
        """Return completion text for the given system and user prompts."""


class ReportsProgress(Protocol):
    def __call__(
        self, *, chars: int, tokens: int | None, thinking: bool = False
    ) -> None:
        """Report collected output. ``tokens`` is set when the API reports it.

        ``thinking`` is set while ``chars`` counts reasoning text, not the answer.
        """


class _StreamReport(Protocol):
    def __call__(
        self, chars: int, tokens: int | None, *, thinking: bool = False
    ) -> None:
        """Report answer or thinking progress from one stream."""


class ReceivesText(Protocol):
    def __call__(self, text: str) -> None:
        """Append one streamed text delta."""

    def reset(self) -> None:
        """Discard text from a failed attempt before retrying."""


@dataclass(frozen=True)
class ModelTarget:
    """API model id, endpoint, and which client should send the request."""

    model: str
    base_url: str | None
    backend: str


def build_request_params(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Copy session request parameters, rejecting ones this client owns.

    ``None`` values are omitted.
    """
    cleaned: dict[str, Any] = {}
    for key, value in (params or {}).items():
        if key in _RESERVED_PARAMS:
            raise ValueError(f"request parameter {key!r} cannot be overridden")
        if value is not None:
            cleaned[key] = value
    return cleaned


def resolve_model_target(model: str, base_url: str | None = None) -> ModelTarget:
    """Return the API model id, base URL, and backend.

    ``anthropic/`` uses the Anthropic Messages API. ``ollama/`` selects a model
    from local Ollama and defaults the base URL to ``http://localhost:11434/v1``.
    An explicit base URL wins over that default.
    """
    chosen = model.strip()
    if not chosen:
        raise ValueError("model must be a non-empty string")

    endpoint = (base_url or "").strip() or None
    if chosen.startswith(_ANTHROPIC_PREFIX):
        name = chosen.removeprefix(_ANTHROPIC_PREFIX).strip()
        if not name:
            raise ValueError("anthropic model name is missing")
        return ModelTarget(name, _anthropic_base_url(endpoint), "anthropic")
    if chosen.startswith(_OLLAMA_PREFIX):
        name = chosen.removeprefix(_OLLAMA_PREFIX).strip()
        if not name:
            raise ValueError("ollama model name is missing")
        return ModelTarget(name, endpoint or DEFAULT_OLLAMA_BASE_URL, "ollama")
    if _is_anthropic_endpoint(endpoint):
        return ModelTarget(chosen, _anthropic_base_url(endpoint), "anthropic")
    if _is_ollama_endpoint(endpoint):
        return ModelTarget(chosen, endpoint, "ollama")
    return ModelTarget(chosen, endpoint, "openai")


def _is_anthropic_endpoint(url: str | None) -> bool:
    return url is not None and "api.anthropic.com" in url.lower()


def _is_ollama_endpoint(url: str | None) -> bool:
    return url is not None and ":11434" in url.lower()


def _anthropic_base_url(url: str | None) -> str | None:
    """Return an Anthropic API root. The SDK appends ``/v1`` itself."""
    if url is None:
        return None
    trimmed = url.rstrip("/")
    trimmed = trimmed.removesuffix("/v1")
    return trimmed or None


@dataclass(frozen=True)
class LanguageModel:
    """Chat completion client for one review session."""

    model: str
    params: Mapping[str, Any] = field(default_factory=dict)
    base_url: str | None = None
    on_progress: ReportsProgress | None = None
    on_text: ReceivesText | None = None

    def __post_init__(self) -> None:
        resolve_model_target(self.model, self.base_url)
        build_request_params(self.params)

    def complete(self, *, system: str, user: str) -> str:
        """Stream one completion, report progress, and return its text."""
        target = resolve_model_target(self.model, self.base_url)
        params = build_request_params(self.params)
        if target.backend == "anthropic":
            return self._complete_anthropic(target, system, user, params)
        return self._complete_openai(target, system, user, params)

    def _report(
        self, chars: int, tokens: int | None, *, thinking: bool = False
    ) -> None:
        if self.on_progress is not None:
            self.on_progress(chars=chars, tokens=tokens, thinking=thinking)

    def _emit(self, text: str) -> None:
        if self.on_text is not None and text:
            self.on_text(text)

    def _reset_text(self) -> None:
        if self.on_text is not None:
            self.on_text.reset()

    def _complete_openai(
        self,
        target: ModelTarget,
        system: str,
        user: str,
        params: Mapping[str, Any],
    ) -> str:
        # Ollama rejects stream_options. Other OpenAI-compatible servers may too.
        include_usage = target.backend == "openai"
        while True:
            try:
                return self._read_openai_stream(
                    target,
                    system,
                    user,
                    params,
                    include_usage=include_usage,
                )
            except OpenAIError as exc:
                if include_usage and _rejects_stream_options(str(exc)):
                    include_usage = False
                    continue
                raise ValueError(str(exc)) from exc

    def _read_openai_stream(
        self,
        target: ModelTarget,
        system: str,
        user: str,
        params: Mapping[str, Any],
        *,
        include_usage: bool,
    ) -> str:
        self._reset_text()
        kwargs = _openai_create_kwargs(params)
        kwargs["stream"] = True
        if include_usage:
            kwargs["stream_options"] = {"include_usage": True}
        with self._openai_client(target.base_url) as client:
            stream = client.chat.completions.create(
                model=target.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                **kwargs,
            )
            if hasattr(stream, "__enter__"):
                with stream:
                    return _collect_openai_text(stream, self._report, self._emit)
            return _collect_openai_text(stream, self._report, self._emit)

    def _openai_client(self, base_url: str | None) -> OpenAI:
        kwargs: dict[str, Any] = {}
        if base_url:
            kwargs["base_url"] = base_url
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key:
            kwargs["api_key"] = api_key
        elif base_url:
            # Local OpenAI-compatible servers such as Ollama ignore the key.
            kwargs["api_key"] = _LOCAL_API_KEY
        return OpenAI(**kwargs)

    def _complete_anthropic(
        self,
        target: ModelTarget,
        system: str,
        user: str,
        params: Mapping[str, Any],
    ) -> str:
        unknown = set(params) - _ANTHROPIC_PARAMS
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unsupported Anthropic parameter: {names}")
        try:
            return self._read_anthropic_stream(target, system, user, params)
        except AnthropicError as exc:
            raise ValueError(str(exc)) from exc

    def _read_anthropic_stream(
        self,
        target: ModelTarget,
        system: str,
        user: str,
        params: Mapping[str, Any],
    ) -> str:
        self._reset_text()
        kwargs = dict(params)
        kwargs.setdefault("max_tokens", _ANTHROPIC_MAX_TOKENS)
        with (
            self._anthropic_client(target.base_url) as client,
            client.messages.stream(
                model=target.model,
                system=system,
                messages=[{"role": "user", "content": user}],
                **kwargs,
            ) as stream,
        ):
            return _collect_anthropic_text(stream, self._report, self._emit)

    def _anthropic_client(self, base_url: str | None) -> Anthropic:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise ValueError("set ANTHROPIC_API_KEY to use an Anthropic model")
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return Anthropic(**kwargs)


def _collect_openai_text(
    stream: object,
    report: _StreamReport,
    emit: Callable[[str], None],
) -> str:
    parts: list[str] = []
    chars = 0
    thinking_chars = 0
    saw_choice = False
    for chunk in stream:  # type: ignore[attr-defined]
        choices = getattr(chunk, "choices", None) or []
        if choices:
            saw_choice = True
            delta = getattr(choices[0], "delta", None)
            reasoning = _reasoning_text(delta)
            if reasoning:
                thinking_chars += len(reasoning)
                report(thinking_chars, None, thinking=True)
            content = getattr(delta, "content", None)
            if isinstance(content, str) and content:
                parts.append(content)
                chars += len(content)
                emit(content)
                report(chars, None)
        tokens = _completion_tokens(getattr(chunk, "usage", None))
        if tokens is not None:
            report(chars, tokens)
    text = "".join(parts).strip()
    if not text:
        if not saw_choice:
            raise ValueError("model returned no choices")
        raise ValueError("model returned empty content")
    return text


def _collect_anthropic_text(
    stream: object,
    report: _StreamReport,
    emit: Callable[[str], None],
) -> str:
    parts: list[str] = []
    chars = 0
    thinking_chars = 0
    for event in stream:  # type: ignore[attr-defined]
        kind = getattr(event, "type", None)
        if kind == "content_block_start" and _is_thinking_block(event):
            report(thinking_chars, None, thinking=True)
            continue
        if kind == "thinking":
            reasoning = getattr(event, "thinking", None)
            if isinstance(reasoning, str) and reasoning:
                thinking_chars += len(reasoning)
                report(thinking_chars, None, thinking=True)
            continue
        if kind != "text":
            continue
        text = getattr(event, "text", None)
        if isinstance(text, str) and text:
            parts.append(text)
            chars += len(text)
            emit(text)
            report(chars, None)
    final = stream.get_final_message()  # type: ignore[attr-defined]
    tokens = _output_tokens(getattr(final, "usage", None))
    text = "".join(parts).strip()
    if not text:
        text = _anthropic_text(final)
        chars = len(text)
        report(chars, None)
    if tokens is not None:
        report(chars, tokens)
    return text


def _completion_tokens(usage: object) -> int | None:
    value = getattr(usage, "completion_tokens", None)
    if isinstance(value, int):
        return value
    return None


def _output_tokens(usage: object) -> int | None:
    value = getattr(usage, "output_tokens", None)
    if isinstance(value, int):
        return value
    return None


_REASONING_FIELDS = ("reasoning", "reasoning_content", "thinking")


def _reasoning_text(delta: object) -> str:
    """Return streamed reasoning, ignoring answer text.

    Ollama sends ``reasoning``. Other OpenAI-compatible servers use
    ``reasoning_content`` or ``thinking``. The first non-empty field wins so a
    duplicate is not counted twice.
    """
    for name in _REASONING_FIELDS:
        value = getattr(delta, name, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _is_thinking_block(event: object) -> bool:
    block = getattr(event, "content_block", None)
    return getattr(block, "type", None) in {"thinking", "redacted_thinking"}


@cache
def _openai_create_params() -> frozenset[str]:
    """Return keyword names accepted by ``chat.completions.create``."""
    return frozenset(
        name
        for name, param in inspect.signature(Completions.create).parameters.items()
        if name != "self" and param.kind is not inspect.Parameter.VAR_KEYWORD
    )


def _openai_create_kwargs(params: Mapping[str, Any]) -> dict[str, Any]:
    """Copy params, sending SDK-unknown fields through ``extra_body``.

    Fields such as Ollama's ``thinking_effort`` are not arguments of
    ``chat.completions.create``. The SDK forwards them only when they are
    placed in ``extra_body``, which is merged into the JSON request. An
    explicit ``extra_body`` value wins when the same key is set both ways.
    """
    accepted = _openai_create_params()
    kwargs: dict[str, Any] = {}
    vendor: dict[str, Any] = {}
    for key, value in params.items():
        if key in accepted:
            kwargs[key] = value
        else:
            vendor[key] = value
    if not vendor:
        return kwargs
    existing = kwargs.get("extra_body")
    if existing is None:
        kwargs["extra_body"] = vendor
        return kwargs
    if not isinstance(existing, Mapping):
        # Callers report ValueError, including a bad --param type.
        names = ", ".join(sorted(vendor))
        raise ValueError(  # noqa: TRY004
            f"extra_body must be a mapping to include {names}"
        )
    kwargs["extra_body"] = {**vendor, **dict(existing)}
    return kwargs


def _rejects_stream_options(error: str) -> bool:
    text = error.lower()
    return "stream_options" in text or "include_usage" in text


def _anthropic_text(response: object) -> str:
    content = getattr(response, "content", None)
    if isinstance(content, str):
        text = content.strip()
        if not text:
            raise ValueError("model returned empty content")
        return text
    parts: list[str] = []
    for block in content or []:
        if getattr(block, "type", None) != "text":
            continue
        text = getattr(block, "text", "")
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    if not parts:
        raise ValueError("model returned empty content")
    return "\n".join(parts)
