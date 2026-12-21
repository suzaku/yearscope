"""System prompts for the monthly summary and year review.

Edit the markdown files in this directory. They are loaded as package data,
and surrounding whitespace is ignored. `{OUTPUT_LANGUAGE}` is substituted
when a prompt is rendered.
"""

from importlib.resources import files

_OUTPUT_LANGUAGE = "{OUTPUT_LANGUAGE}"


def read_prompt(name: str) -> str:
    """Return the text of a prompt file, without surrounding whitespace."""
    text = files(__package__).joinpath(name).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"prompt file is empty: {name}")
    return text


def render_system_prompt(template: str, output_language: str) -> str:
    """Substitute the output language into a system prompt template.

    The placeholder is replaced literally. Other braces, including JSON
    schemas in the monthly prompt, are left unchanged.
    """
    language = output_language.strip()
    if not language:
        raise ValueError("output language is empty")
    if template.count(_OUTPUT_LANGUAGE) != 1:
        raise ValueError("prompt must contain {OUTPUT_LANGUAGE} exactly once")
    rendered = template.replace(_OUTPUT_LANGUAGE, language)
    if _OUTPUT_LANGUAGE in rendered:
        raise ValueError("prompt still contains {OUTPUT_LANGUAGE}")
    return rendered


MONTH_SUMMARY_SYSTEM_PROMPT = read_prompt("month_summary.md")
YEAR_REVIEW_SYSTEM_PROMPT = read_prompt("year_review.md")
