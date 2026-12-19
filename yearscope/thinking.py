"""Default request fields that turn thinking off for each model family.

OpenAI, Anthropic, and Qwen4 do not share a switch. Sending the wrong one
either does nothing or makes the request fail, so the default is chosen from
the model id and which API will receive it.
"""

import re
from collections.abc import Mapping
from typing import Any

_CLAUDE_ID = re.compile(
    r"claude-(?P<family>opus|sonnet|haiku|fable|mythos)"
    r"(?:-(?P<major>\d+))?"
    r"(?:[.-](?P<minor>\d{1,2}))?"
    r"(?:-preview)?"
    r"(?:-\d{8})?$",
    re.IGNORECASE,
)

# These reject reasoning_effort="none". The value is the lowest effort they accept.
_OPENAI_LOWEST_EFFORT: tuple[tuple[str, str], ...] = (
    ("gpt-6-astra", "low"),
    ("gpt-6.1-sol", "low"),
    ("gpt-6.2-astra", "low"),
    ("gpt-6.2-sol", "low"),
    ("gpt-6.3-astra", "low"),
    ("o1", "low"),
)

_OPENAI_NON_REASONING_PREFIXES = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-4-turbo",
    "gpt-4-",
    "gpt-3.5",
    "chatgpt-4o",
)


def disable_thinking_params(model: str, *, backend: str) -> dict[str, Any]:
    """Return fields that turn thinking off, omitting any the model would reject."""
    if backend == "anthropic":
        return _anthropic_thinking_off(model)
    if backend == "ollama" or "qwen4" in model.lower():
        # Ollama maps this to think=false. Qwen4 otherwise defaults to high.
        return {"reasoning_effort": "none"}
    return _openai_thinking_off(model)


def relax_rejected_thinking(
    params: Mapping[str, Any], error: str
) -> dict[str, Any] | None:
    """Return a one-step fallback when the API rejects the thinking control.

    ``None`` means the error is not about that control, so the caller should
    surface it instead of retrying.
    """
    text = error.lower()
    adjusted = dict(params)
    effort = adjusted.get("reasoning_effort")
    if effort is not None and "reasoning_effort" in text:
        if (
            "unsupported parameter" in text
            or "not supported with this model" in text
        ):
            adjusted.pop("reasoning_effort")
            return adjusted
        if effort == "none" and "none" in text:
            adjusted["reasoning_effort"] = "low"
            return adjusted
    thinking = adjusted.get("thinking")
    if isinstance(thinking, dict) and "thinking" in text and (
        "invalid" in text or "unsupported" in text or "not supported" in text
    ):
        adjusted.pop("thinking")
        return adjusted
    return None


def _openai_thinking_off(model: str) -> dict[str, Any]:
    name = model.lower().rsplit("/", 1)[-1]
    if name == "gpt-4" or name.startswith(_OPENAI_NON_REASONING_PREFIXES):
        return {}
    for prefix, effort in _OPENAI_LOWEST_EFFORT:
        if name == prefix or name.startswith(prefix + "-"):
            return {"reasoning_effort": effort}
    return {"reasoning_effort": "none"}


def _anthropic_thinking_off(model: str) -> dict[str, Any]:
    parsed = _parse_claude_id(model)
    if parsed is None:
        return {}
    family, major, minor = parsed
    if family in {"fable", "mythos"} or (family == "opus" and major == 5 and minor == 5):
        # These models reject thinking.type=disabled. Effort is the control.
        return {"output_config": {"effort": "low"}}
    if family == "sonnet" and major == 5 and minor == 5:
        # Lowest accepted setting: up-front thinking off, not type=disabled.
        return {"thinking": {"type": "between_tools"}}
    if major == 5:
        return {"thinking": {"type": "disabled"}}
    # Claude 4 and older are off unless thinking is explicitly enabled.
    return {}


def _parse_claude_id(model: str) -> tuple[str, int | None, int | None] | None:
    name = model.lower().rsplit("/", 1)[-1]
    match = _CLAUDE_ID.fullmatch(name)
    if match is None:
        return None
    major = match.group("major")
    minor = match.group("minor")
    return (
        match.group("family"),
        int(major) if major is not None else None,
        int(minor) if minor is not None else None,
    )
