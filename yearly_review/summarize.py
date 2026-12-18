"""First pass of the yearly review: summarize each month of daily notes.

The year-review pass consumes these summaries instead of the original notes,
so each summary has to keep the details a later pass would otherwise lose.
"""

import calendar
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from yearly_review.llm import CompletesPrompt
from yearly_review.notes import read_daily_notes

MONTH_SUMMARY_SYSTEM_PROMPT = """\
Summarize one month of daily notes for a later year-review pass.

Be faithful to the notes. Keep the people, projects, decisions, events,
and unfinished threads a year review would need. Leave out days that add
nothing. Do not invent details, judge the author, or give advice. Write
in the language of the notes."""


class SummarizesMonth(Protocol):
    def __call__(self, *, year: int, month: str, notes: str) -> str:
        """Return a self-contained summary for one month of daily notes."""


@dataclass(frozen=True)
class MonthSummary:
    """One month's summary, ready for the year-review pass."""

    month: int
    summary: str


def format_month_summary_prompt(*, year: int, month: str, notes: str) -> str:
    """Format the user message for one month's summary request."""
    return f"Year: {year}\nMonth: {month}\n\n{notes}"


class MonthSummarizer:
    """Summarize one month of daily notes."""

    def __init__(self, lm: CompletesPrompt) -> None:
        self._lm = lm

    def __call__(self, *, year: int, month: str, notes: str) -> str:
        return self._lm.complete(
            system=MONTH_SUMMARY_SYSTEM_PROMPT,
            user=format_month_summary_prompt(year=year, month=month, notes=notes),
        )


def format_month_notes(notes: Sequence[tuple[str, str]]) -> str:
    """Join daily notes into one model input, each headed by its filename."""
    sections: list[str] = []
    for name, body in notes:
        text = body.strip()
        heading = f"## {name}"
        sections.append(f"{heading}\n{text}" if text else heading)
    return "\n\n".join(sections)


def load_month_notes(
    folder: Path | str,
    groups: Sequence[tuple[int, Sequence[str]]],
) -> Iterator[tuple[int, list[tuple[str, str]]]]:
    """Yield each grouped month's notes in order, reading one month at a time."""
    for month, names in groups:
        yield month, read_daily_notes(folder, names)


def notes_have_text(notes: Sequence[tuple[str, str]]) -> bool:
    """Return whether any note in one month contains non-whitespace text."""
    return any(body.strip() for _, body in notes)


def has_note_text(months: Iterable[tuple[int, Sequence[tuple[str, str]]]]) -> bool:
    """Return whether any loaded note contains non-whitespace text."""
    return any(notes_have_text(notes) for _, notes in months)


def summarize_month(
    year: int,
    month: int,
    notes: Sequence[tuple[str, str]],
    summarizer: SummarizesMonth | None,
) -> MonthSummary:
    """Summarize one month of notes that contain text."""
    if not notes_have_text(notes):
        raise ValueError("nothing to summarize")
    if summarizer is None:
        raise ValueError("a summarizer is required when notes contain text")
    summary = summarizer(
        year=year,
        month=calendar.month_name[month],
        notes=format_month_notes(notes),
    )
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError(f"empty summary for {calendar.month_name[month]}")
    return MonthSummary(month=month, summary=summary.strip())


def summarize_months(
    year: int,
    months: Iterable[tuple[int, Sequence[tuple[str, str]]]],
    summarizer: SummarizesMonth | None = None,
) -> Iterator[MonthSummary]:
    """Yield a summary for each loaded month that has text, in order.

    Months whose notes are blank are omitted. Each summary is yielded as soon
    as that month is done, so the caller can write it before the next month
    starts. The yielded summaries are the input to the year-review pass.
    """
    for month, notes in months:
        if not notes_have_text(notes):
            continue
        yield summarize_month(year, month, notes, summarizer)


def render_month_update(year: int, summary: MonthSummary, *, first: bool) -> str:
    """Render the text to append when one month's summary is ready."""
    section = f"## {calendar.month_name[summary.month]}\n{summary.summary.strip()}\n"
    if first:
        return f"# {year} monthly summaries\n\n{section}"
    return f"\n{section}"


def render_month_summaries(year: int, summaries: Sequence[MonthSummary]) -> str:
    """Render monthly summaries. Does not include the original notes."""
    if not summaries:
        return f"# {year} monthly summaries\n\n_No daily notes found._\n"
    return "".join(
        render_month_update(year, item, first=index == 0)
        for index, item in enumerate(summaries)
    )
