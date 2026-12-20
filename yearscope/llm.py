"""OpenAI-compatible and Anthropic clients for single-turn text completions."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from anthropic import Anthropic, AnthropicError
from openai import OpenAI, OpenAIError

from yearscope.thinking import disable_thinking_params, relax_rejected_thinking

_RESERVED_PARAMS = frozenset({"model", "messages", "system"})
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
            merged[key] = {name: item for name, item in extra.items() if item is not None}
            continue
        merged[key] = value
    if merged.get("stream"):
        raise ValueError("streaming is not supported")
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

    def __post_init__(self) -> None:
        resolve_model_target(self.model, self.base_url)
        build_request_params(self.params)

    def complete(self, *, system: str, user: str) -> str:
        """Run one non-cached completion and return its text."""
        target = resolve_model_target(self.model, self.base_url)
        params = merge_request_params(
            disable_thinking_params(target.model, backend=target.backend),
            self.params,
        )
        if target.backend == "anthropic":
            return self._complete_anthropic(target, system, user, params)
        return self._complete_openai(target, system, user, params)

    def _complete_openai(
        self,
        target: ModelTarget,
        system: str,
        user: str,
        params: dict[str, Any],
    ) -> str:
        try:
            return _openai_text(self._openai_response(target, system, user, params))
        except (OpenAIError, TypeError) as exc:
            adjusted = relax_rejected_thinking(params, str(exc))
            if adjusted is None:
                raise ValueError(str(exc)) from exc
            try:
                return _openai_text(
                    self._openai_response(target, system, user, adjusted)
                )
            except (OpenAIError, TypeError) as retry_exc:
                raise ValueError(str(retry_exc)) from retry_exc

    def _openai_response(
        self,
        target: ModelTarget,
        system: str,
        user: str,
        params: Mapping[str, Any],
    ) -> object:
        with self._openai_client(target.base_url) as client:
            return client.chat.completions.create(
                model=target.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                **params,
            )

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
            return _anthropic_text(self._anthropic_response(target, system, user, params))
        except AnthropicError as exc:
            adjusted = relax_rejected_thinking(params, str(exc))
            if adjusted is None:
                raise ValueError(str(exc)) from exc
            try:
                return _anthropic_text(
                    self._anthropic_response(target, system, user, adjusted)
                )
            except AnthropicError as retry_exc:
                raise ValueError(str(retry_exc)) from retry_exc

    def _anthropic_response(
        self,
        target: ModelTarget,
        system: str,
        user: str,
        params: Mapping[str, Any],
    ) -> object:
        kwargs = dict(params)
        kwargs.setdefault("max_tokens", _ANTHROPIC_MAX_TOKENS)
        with self._anthropic_client(target.base_url) as client:
            return client.messages.create(
                model=target.model,
                system=system,
                messages=[{"role": "user", "content": user}],
                **kwargs,
            )

    def _anthropic_client(self, base_url: str | None) -> Anthropic:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise ValueError("set ANTHROPIC_API_KEY to use an Anthropic model")
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return Anthropic(**kwargs)


def _openai_text(response: object) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise ValueError("model returned no choices")
    message = getattr(choices[0], "message", None)
    print(message.model_dump())
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("model returned empty content")
    return content.strip()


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
