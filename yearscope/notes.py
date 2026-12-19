"""Find daily notes named like ``2026-01-03.md`` and group them by month."""

import re
from collections.abc import Iterable, Sequence
from datetime import date
from itertools import groupby
from pathlib import Path


def filter_daily_note_names(names: Iterable[str], year: int) -> list[str]:
    """Return daily note filenames from ``names`` that belong to ``year``.

    A daily note starts with that year's ``YYYY-MM-DD`` and ends with ``.md``.
    Text between the date and the extension is ignored. Invalid calendar dates
    are ignored. Results keep the order of ``names``.
    """
    pattern = re.compile(rf"^{year:04d}-(?P<month>\d{{2}})-(?P<day>\d{{2}}).*\.md$")
    selected: list[str] = []
    for name in names:
        match = pattern.fullmatch(name)
        if match is None:
            continue
        try:
            date(year, int(match.group("month")), int(match.group("day")))
        except ValueError:
            continue
        selected.append(name)
    return selected


def group_daily_note_names(names: Iterable[str]) -> list[tuple[int, list[str]]]:
    """Group already selected daily note filenames by month.

    Each item is ``(month, filenames)``. Months are in calendar order, and
    filenames within a month are sorted by date, then name. Months with no
    notes are omitted. The month comes from the filename, not the file contents.
    """
    return [
        (int(month), list(filenames))
        for month, filenames in groupby(sorted(names), key=lambda name: name[5:7])
    ]


def list_daily_note_names(folder: Path | str, year: int) -> list[str]:
    """Return daily note filenames in ``folder`` for ``year``.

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
