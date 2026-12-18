"""Find daily notes named like ``2026-01-03_Sat.md`` and group them by month."""

import re
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

_DAILY_NOTE_RE = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})_(?P<weekday>[A-Za-z]{3})\.md$"
)
_WEEKDAYS = frozenset({"mon", "tue", "wed", "thu", "fri", "sat", "sun"})


def parse_daily_note_date(name: str) -> date | None:
    """Return the date encoded in a daily note filename, or None.

    The name must look like ``2026-01-03_Sat.md``: a real calendar date, a
    three-letter English weekday, and a ``.md`` extension. The weekday is not
    checked against the date, so a mislabeled note is still collected.
    """
    match = _DAILY_NOTE_RE.fullmatch(name)
    if match is None or match.group("weekday").lower() not in _WEEKDAYS:
        return None
    try:
        return date(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
        )
    except ValueError:
        return None


def filter_daily_note_names(names: Iterable[str], year: int) -> list[str]:
    """Return daily note filenames from ``names`` that belong to ``year``.

    Results are sorted by date, then by filename. Names that are not daily
    notes are ignored. The year comes from the ``YYYY-MM-DD`` prefix.
    """
    selected: list[tuple[date, str]] = []
    for name in names:
        note_date = parse_daily_note_date(name)
        if note_date is not None and note_date.year == year:
            selected.append((note_date, name))
    selected.sort(key=lambda item: (item[0], item[1]))
    return [name for _, name in selected]


def group_daily_note_names(names: Iterable[str], year: int) -> list[tuple[int, list[str]]]:
    """Group daily note filenames for ``year`` by month.

    Each item is ``(month, filenames)``. Months are in calendar order, and
    filenames within a month are sorted by date, then name. Months with no
    notes are omitted. The month comes from the filename, not the file contents.
    """
    grouped: dict[int, list[str]] = {}
    for name in filter_daily_note_names(names, year):
        note_date = parse_daily_note_date(name)
        if note_date is None:
            continue
        grouped.setdefault(note_date.month, []).append(name)
    return [(month, grouped[month]) for month in sorted(grouped)]


def list_daily_note_names(folder: Path | str, year: int) -> list[str]:
    """Return daily note filenames in ``folder`` for ``year``, sorted by date.

    Only files directly inside ``folder`` are considered. Subdirectories are
    not searched. Raises ``FileNotFoundError`` if ``folder`` does not exist.
    """
    directory = Path(folder)
    names = [entry.name for entry in directory.iterdir() if entry.is_file()]
    return filter_daily_note_names(names, year)


def read_daily_notes(folder: Path | str, names: Sequence[str]) -> list[tuple[str, str]]:
    """Return each note's filename and UTF-8 contents, in the given order.

    Raises ``OSError`` if a note cannot be read, and ``ValueError`` if a note
    is not valid UTF-8.
    """
    directory = Path(folder)
    notes: list[tuple[str, str]] = []
    for name in names:
        path = directory / name
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"not valid UTF-8: {path}") from exc
        notes.append((name, text))
    return notes
