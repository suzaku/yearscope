"""Collect daily notes, summarize each month, and draft a year review."""

from yearly_review.notes import (
    filter_daily_note_names,
    group_daily_note_names,
    list_daily_note_names,
    read_daily_notes,
)
from yearly_review.review import review_year
from yearly_review.summarize import MonthSummary, summarize_months

__all__ = [
    "MonthSummary",
    "filter_daily_note_names",
    "group_daily_note_names",
    "list_daily_note_names",
    "read_daily_notes",
    "review_year",
    "summarize_months",
]
