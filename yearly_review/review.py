"""Second pass of the yearly review: draft a year review from monthly summaries.

The year-review pass reads those summaries, not the original notes.
"""

import calendar
from collections.abc import Sequence
from typing import Protocol

from yearly_review.llm import CompletesPrompt
from yearly_review.summarize import MonthSummary

YEAR_REVIEW_SYSTEM_PROMPT = """\
Write a year review from monthly summaries of daily notes.

Be faithful to the summaries. Keep the people, projects, decisions,
events, and unfinished threads that shaped the year. Trace what
continued, changed, or was left open across months. Do not invent
details, judge the author, or give advice. Write in the language of
the summaries."""


class ReviewsYear(Protocol):
    def __call__(self, *, year: int, summaries: str) -> str:
        """Return a self-contained year review drafted from monthly summaries."""


def format_year_review_prompt(*, year: int, summaries: str) -> str:
    """Format the user message for the year-review request."""
    return f"Year: {year}\n\n{summaries}"


class YearReviewer:
    """Draft a year review from monthly summaries."""

    def __init__(self, lm: CompletesPrompt) -> None:
        self._lm = lm

    def __call__(self, *, year: int, summaries: str) -> str:
        return self._lm.complete(
            system=YEAR_REVIEW_SYSTEM_PROMPT,
            user=format_year_review_prompt(year=year, summaries=summaries),
        )


def format_month_summaries(summaries: Sequence[MonthSummary]) -> str:
    """Join monthly summaries into one model input, in the given order."""
    sections = [
        f"## {calendar.month_name[item.month]}\n{item.summary.strip()}"
        for item in summaries
    ]
    return "\n\n".join(sections)


def review_year(
    year: int,
    summaries: Sequence[MonthSummary],
    reviewer: ReviewsYear | None,
) -> str:
    """Draft a year review from monthly summaries that contain text."""
    usable = [item for item in summaries if item.summary.strip()]
    if not usable:
        raise ValueError("nothing to review")
    if reviewer is None:
        raise ValueError("a reviewer is required when summaries contain text")
    review = reviewer(year=year, summaries=format_month_summaries(usable))
    if not isinstance(review, str) or not review.strip():
        raise ValueError(f"empty review for {year}")
    return review.strip()


def render_year_review(year: int, review: str) -> str:
    """Render a year review section, including its trailing newline."""
    return f"# {year} year review\n\n{review.strip()}\n"
