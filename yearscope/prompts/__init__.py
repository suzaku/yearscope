"""System prompts for the monthly summary and year review.

Edit the markdown files in this directory. They are loaded as package data,
and surrounding whitespace is ignored.
"""

from importlib.resources import files


def read_prompt(name: str) -> str:
    """Return the text of a prompt file, without surrounding whitespace."""
    text = files(__package__).joinpath(name).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"prompt file is empty: {name}")
    return text


MONTH_SUMMARY_SYSTEM_PROMPT = read_prompt("month_summary.md")
YEAR_REVIEW_SYSTEM_PROMPT = read_prompt("year_review.md")
