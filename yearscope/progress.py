"""Stderr status block for month and year-review generation.

The block keeps finished months visible and rewrites itself in place on a
terminal. Call ``suspend`` before writing the review to that same terminal,
then ``resume``. Otherwise each state change is printed once, so a redirected
log stays readable.
"""

import calendar
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

_LABEL_WIDTH = 9
_STATE_WIDTH = 10
_DRAW_INTERVAL = 0.1


def format_status_line(label: str, state: str, detail: str = "") -> str:
    """Align one status row. Detail is omitted when empty."""
    line = f"{label:<{_LABEL_WIDTH}}  {state:<{_STATE_WIDTH}}"
    if detail:
        line = f"{line}  {detail}"
    return line.rstrip()


def format_progress_detail(
    *,
    elapsed: float | None,
    chars: int,
    tokens: int | None,
    final: bool,
) -> str:
    """Format elapsed time and the size of one generation.

    Characters are exact and available while text is arriving. Token counts
    replace them only on the finished line, and only when the API reported one.
    """
    parts: list[str] = []
    if elapsed is not None:
        parts.append(f"{max(0, int(elapsed))}s")
    if final and tokens is not None:
        parts.append(f"{tokens:,} tokens")
    elif chars:
        parts.append(f"{chars:,} chars")
    return "  ".join(parts)


@dataclass
class _Row:
    key: str
    label: str
    state: str
    started: float | None = None
    elapsed: float | None = None
    chars: int = 0
    tokens: int | None = None


class StatusBlock:
    """Month and year-review progress, drawn as one block."""

    def __init__(
        self,
        sink: TextIO,
        *,
        live: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sink = sink
        self._live = live
        self._clock = clock
        self._rows: list[_Row] = []
        self._index: dict[str, _Row] = {}
        self._active: str | None = None
        self._drawn = 0
        self._last_draw: float | None = None
        self._printed: dict[str, str] = {}

    def on_progress(
        self, *, chars: int, tokens: int | None, thinking: bool = False
    ) -> None:
        """Update the active row from a streaming completion.

        Reasoning switches the row to thinking and hides the character count.
        Answer text switches it to generating. Either change is drawn
        immediately; later character updates are throttled.
        """
        row = self._active_row()
        if row is None:
            return
        phase_changed = False
        if thinking:
            if row.state != "thinking":
                row.state = "thinking"
                phase_changed = True
            row.chars = 0
        else:
            if chars and row.state in {"starting", "thinking"}:
                row.state = "generating"
                phase_changed = True
            row.chars = chars
        if tokens is not None:
            row.tokens = tokens
        self._draw(live=not phase_changed)

    def mark_stored(self, month: int) -> None:
        """Record a month reused from storage."""
        self._upsert_month(month, "stored")
        self._ensure_review()
        self._draw()

    def mark_generating(self, month: int) -> None:
        """Mark a month as in progress, before its phase is known."""
        row = self._upsert_month(month, "starting")
        row.started = self._clock()
        row.elapsed = None
        row.chars = 0
        row.tokens = None
        self._active = row.key
        self._ensure_review()
        self._draw()

    def mark_generated(self, month: int) -> None:
        """Freeze a month that just finished generating."""
        self._finish(f"month-{month}")

    def mark_review_generating(self) -> None:
        """Mark the year review as in progress, before its phase is known."""
        row = self._ensure_review()
        row.state = "starting"
        row.started = self._clock()
        row.elapsed = None
        row.chars = 0
        row.tokens = None
        self._active = row.key
        self._draw()

    def mark_review_generated(self) -> None:
        """Freeze the year review."""
        self._finish("review")

    def deactivate(self) -> None:
        """Stop applying stream updates after a failed generation."""
        self._active = None

    def suspend(self) -> None:
        """Clear the live block so other terminal output can be written."""
        if not self._live or not self._drawn:
            return
        self._sink.write(f"\x1b[{self._drawn}A")
        for _ in range(self._drawn):
            self._sink.write("\x1b[2K\n")
        self._sink.write(f"\x1b[{self._drawn}A")
        self._drawn = 0
        self._sink.flush()

    def resume(self) -> None:
        """Draw the block again after other terminal output."""
        if self._live:
            self._redraw()

    def _finish(self, key: str) -> None:
        row = self._index.get(key)
        if row is None:
            return
        if row.started is not None:
            row.elapsed = self._clock() - row.started
        row.state = "generated"
        if self._active == key:
            self._active = None
        self._draw()

    def _upsert_month(self, month: int, state: str) -> _Row:
        key = f"month-{month}"
        row = self._index.get(key)
        if row is None:
            row = _Row(key=key, label=calendar.month_name[month], state=state)
            review = self._index.get("review")
            if review is None:
                self._rows.append(row)
            else:
                self._rows.insert(self._rows.index(review), row)
            self._index[key] = row
            return row
        row.state = state
        return row

    def _ensure_review(self) -> _Row:
        row = self._index.get("review")
        if row is not None:
            return row
        row = _Row(key="review", label="Review", state="waiting")
        self._rows.append(row)
        self._index["review"] = row
        return row

    def _active_row(self) -> _Row | None:
        if self._active is None:
            return None
        return self._index.get(self._active)

    def _detail(self, row: _Row) -> str:
        if row.state not in {"starting", "thinking", "generating", "generated"}:
            return ""
        elapsed = row.elapsed
        if row.state != "generated" and row.started is not None:
            elapsed = self._clock() - row.started
        return format_progress_detail(
            elapsed=elapsed,
            chars=0 if row.state in {"starting", "thinking"} else row.chars,
            tokens=row.tokens,
            final=row.state == "generated",
        )

    def _render_row(self, row: _Row) -> str:
        return format_status_line(row.label, row.state, self._detail(row))

    def _draw(self, *, live: bool = False) -> None:
        if self._live:
            now = self._clock()
            if (
                live
                and self._last_draw is not None
                and now - self._last_draw < _DRAW_INTERVAL
            ):
                return
            self._last_draw = now
            self._redraw()
            return
        if live:
            return
        for row in self._rows:
            rendered = self._render_row(row)
            if self._printed.get(row.key) == rendered:
                continue
            self._sink.write(rendered + "\n")
            self._printed[row.key] = rendered
        self._sink.flush()

    def _redraw(self) -> None:
        if self._drawn:
            self._sink.write(f"\x1b[{self._drawn}A")
        lines = [self._render_row(row) for row in self._rows]
        for line in lines:
            self._sink.write("\x1b[2K" + line + "\n")
        self._drawn = len(lines)
        self._sink.flush()
