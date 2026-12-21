"""Second pass of the yearly review: draft a year review from monthly summaries.

The year-review pass reads those summaries, not the original notes.
The system prompt is yearscope/prompts/year_review.md.
"""

import calendar
import json
from collections.abc import Sequence
from typing import Any, Protocol

from yearscope.llm import CompletesPrompt
from yearscope.summarize import MonthSummary


class ReviewsYear(Protocol):
    def __call__(self, *, year: int, summaries: str) -> str:
        """Return a year review drafted from a JSON array of monthly summaries."""


def complete_year_review(
    lm: CompletesPrompt, *, year: int, summaries: str, system: str
) -> str:
    """Draft a year review from a JSON array of monthly summaries."""
    return lm.complete(
        system=system,
        user=f"Year: {year}\n\n{summaries}",
    )


def format_month_summaries(summaries: Sequence[MonthSummary]) -> str:
    """Encode monthly JSON summaries as one array, in the given order."""
    return json.dumps(
        [_load_month_summary(item) for item in summaries],
        ensure_ascii=False,
        indent=2,
    )


def _load_month_summary(item: MonthSummary) -> dict[str, Any]:
    """Parse one stored monthly summary as a JSON object."""
    name = calendar.month_name[item.month]
    try:
        loaded = json.loads(item.summary)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"monthly summary for {name} is not valid JSON: {exc.msg}"
        ) from exc
    if not isinstance(loaded, dict):
        # Stored model output, not a bad argument type. Callers report ValueError.
        raise ValueError(f"monthly summary for {name} is not a JSON object")  # noqa: TRY004
    return loaded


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
