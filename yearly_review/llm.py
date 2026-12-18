"""Thin LiteLLM client for single-turn text completions."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import litellm

# Hide LiteLLM's "Give Feedback / Get Help" console noise.
litellm.suppress_debug_info = True

_RESERVED_PARAMS = frozenset({"model", "messages"})

DEFAULT_REQUEST_PARAMS: dict[str, Any] = {
    "reasoning_effort": "none",
    "drop_params": True,
}


class CompletesPrompt(Protocol):
    def complete(self, *, system: str, user: str) -> str:
        """Return completion text for the given system and user prompts."""


def build_request_params(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge session request parameters onto defaults with thinking disabled."""
    merged = dict(DEFAULT_REQUEST_PARAMS)
    if not params:
        return merged

    for key, value in params.items():
        if key in _RESERVED_PARAMS:
            raise ValueError(f"request parameter {key!r} cannot be overridden")
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value

    if merged.get("stream"):
        raise ValueError("streaming is not supported")
    return merged


@dataclass(frozen=True)
class LanguageModel:
    """LiteLLM chat completion client for one review session."""

    model: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must be a non-empty string")
        build_request_params(self.params)

    def request_params(self) -> dict[str, Any]:
        """Return effective LiteLLM kwargs for each completion call."""
        return build_request_params(self.params)

    def complete(self, *, system: str, user: str) -> str:
        """Run one non-cached chat completion and return its text."""
        response = litellm.completion(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **self.request_params(),
        )
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise ValueError("model returned no choices")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("model returned empty content")
        return content.strip()


def open_language_model(
    model: str,
    params: Mapping[str, Any] | None = None,
) -> LanguageModel:
    """Create a LiteLLM client for one review session without caching."""
    return LanguageModel(model=model, params=dict(params) if params else {})
