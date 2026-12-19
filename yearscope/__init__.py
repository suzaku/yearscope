"""Collect daily notes, summarize each month, and draft a year review."""

from yearscope.notes import (
    filter_daily_note_names,
    group_daily_note_names,
    list_daily_note_names,
    read_daily_notes,
)
from yearscope.review import review_year
from yearscope.summarize import MonthSummary, summarize_months

__all__ = [
    "MonthSummary",
    "filter_daily_note_names",
    "group_daily_note_names",
    "list_daily_note_names",
    "read_daily_notes",
    "review_year",
    "summarize_months",
]
