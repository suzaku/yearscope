"""On-disk cache of monthly summaries.

Caches are versioned only by the SHA-256 checksum of
``yearly_review/prompts/month_summary.md``. Editing the year-review prompt or
the daily notes does not invalidate them.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil


def default_cache_dir() -> Path:
    """Return the local directory that stores monthly summary caches.

    ``XDG_CACHE_HOME`` is used when set. Otherwise the directory is
    ``~/.cache/yearly-review/month-summaries``.
    """
    configured = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(configured) if configured else Path.home() / ".cache"
    return root / "yearly-review" / "month-summaries"


def clear_month_summary_cache(root: Path) -> None:
    """Delete every cached monthly summary under ``root``.

    This removes all prompt versions, not only the current month-summary prompt.
    A missing directory is left missing.
    """
    if not root.exists():
        return
    if not root.is_dir():
        root.unlink()
        return
    shutil.rmtree(root)


@dataclass(frozen=True)
class MonthSummaryCache:
    """Monthly summaries for one checksum of the month-summary prompt."""

    root: Path
    prompt_checksum: str

    def get(self, year: int, month: int) -> str | None:
        """Return the stored summary, or None on a miss or unreadable file."""
        try:
            text = self._path(year, month).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            return None
        return text or None

    def put(self, year: int, month: int, summary: str) -> None:
        """Store a summary for one month, replacing any previous file."""
        text = summary.strip()
        if not text:
            raise ValueError("cannot cache an empty summary")
        path = self._path(year, month)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(path)

    def _path(self, year: int, month: int) -> Path:
        return self.root / self.prompt_checksum / str(year) / f"{month:02d}.md"
