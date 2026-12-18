"""System prompts for the monthly summary and year review.

Edit the markdown files in this directory. They are loaded as package data,
and surrounding whitespace is ignored. Monthly summary caches are versioned
by the raw-byte checksum of ``month_summary.md`` only, so editing the
year-review prompt does not invalidate them.
"""

import hashlib
from importlib.resources import files


def read_prompt(name: str) -> str:
    """Return the text of a prompt file, without surrounding whitespace."""
    text = files(__package__).joinpath(name).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"prompt file is empty: {name}")
    return text


def prompt_checksum(name: str) -> str:
    """Return the SHA-256 checksum of a prompt file's raw bytes."""
    data = files(__package__).joinpath(name).read_bytes()
    return hashlib.sha256(data).hexdigest()


# The month-summary prompt this process will send. The year-review prompt is
# intentionally not part of the cache version.
_MONTH_SUMMARY_PROMPT_BYTES = files(__package__).joinpath("month_summary.md").read_bytes()


def month_summary_prompt_checksum() -> str:
    """Return the checksum that versions monthly summary caches.

    This is the SHA-256 checksum of the packaged ``month_summary.md`` bytes
    only. Editing the year-review prompt does not change it.
    """
    return hashlib.sha256(_MONTH_SUMMARY_PROMPT_BYTES).hexdigest()


MONTH_SUMMARY_SYSTEM_PROMPT = read_prompt("month_summary.md")
YEAR_REVIEW_SYSTEM_PROMPT = read_prompt("year_review.md")
