"""OpenAI-compatible and Anthropic clients for single-turn text completions."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from anthropic import Anthropic, AnthropicError
from openai import OpenAI, OpenAIError

from yearscope.thinking import disable_thinking_params, relax_rejected_thinking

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
    def __call__(self, *, chars: int, tokens: int | None) -> None:
        """Report collected output. ``tokens`` is set when the API reports it."""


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
    """Copy session request parameters, rejecting ones this client owns."""
    return merge_request_params({}, params)


def merge_request_params(
    defaults: Mapping[str, Any], params: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Overlay session parameters on defaults. ``None`` removes a default."""
    merged = dict(defaults)
    for key, value in (params or {}).items():
        if key in _RESERVED_PARAMS:
            raise ValueError(f"request parameter {key!r} cannot be overridden")
        if value is None:
            merged.pop(key, None)
            continue
        if (
            key == "extra_body"
            and isinstance(merged.get(key), dict)
            and isinstance(value, dict)
        ):
            extra = dict(merged[key])
            extra.update(value)
            merged[key] = {
                name: item for name, item in extra.items() if item is not None
            }
            continue
        merged[key] = value
    return merged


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
        params = merge_request_params(
            disable_thinking_params(target.model, backend=target.backend),
            self.params,
        )
        if target.backend == "anthropic":
            return self._complete_anthropic(target, system, user, params)
        return self._complete_openai(target, system, user, params)

    def _report(self, chars: int, tokens: int | None) -> None:
        if self.on_progress is not None:
            self.on_progress(chars=chars, tokens=tokens)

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
        params: dict[str, Any],
    ) -> str:
        current = dict(params)
        # Ollama rejects stream_options. Other OpenAI-compatible servers may too.
        include_usage = target.backend == "openai"
        relaxed = False
        while True:
            try:
                return self._read_openai_stream(
                    target,
                    system,
                    user,
                    current,
                    include_usage=include_usage,
                )
            except (OpenAIError, TypeError) as exc:
                adjusted = (
                    None if relaxed else relax_rejected_thinking(current, str(exc))
                )
                if adjusted is not None:
                    current = adjusted
                    relaxed = True
                    continue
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
        kwargs = dict(params)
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
        params: dict[str, Any],
    ) -> str:
        unknown = set(params) - _ANTHROPIC_PARAMS
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unsupported Anthropic parameter: {names}")
        try:
            return self._read_anthropic_stream(target, system, user, params)
        except AnthropicError as exc:
            adjusted = relax_rejected_thinking(params, str(exc))
            if adjusted is None:
                raise ValueError(str(exc)) from exc
            try:
                return self._read_anthropic_stream(target, system, user, adjusted)
            except AnthropicError as retry_exc:
                raise ValueError(str(retry_exc)) from retry_exc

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
    report: Callable[[int, int | None], None],
    emit: Callable[[str], None],
) -> str:
    parts: list[str] = []
    chars = 0
    saw_choice = False
    for chunk in stream:  # type: ignore[attr-defined]
        choices = getattr(chunk, "choices", None) or []
        if choices:
            saw_choice = True
            delta = getattr(choices[0], "delta", None)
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
    report: Callable[[int, int | None], None],
    emit: Callable[[str], None],
) -> str:
    parts: list[str] = []
    chars = 0
    for text in getattr(stream, "text_stream", ()):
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
