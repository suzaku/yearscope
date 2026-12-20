"""Persistent monthly summaries for identical review inputs."""

import hashlib
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol

from yearscope.prompts import MONTH_SUMMARY_SYSTEM_PROMPT, YEAR_REVIEW_SYSTEM_PROMPT


class _Hash(Protocol):
    def update(self, data: bytes, /) -> None: ...

    def digest(self) -> bytes: ...


def default_data_dir() -> Path:
    """Return the platform-appropriate directory for yearscope data."""
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA", "").strip()
        if root:
            return Path(root) / "yearscope"
        return Path.home() / "AppData" / "Local" / "yearscope"
    return Path.home() / ".yearscope"


def summary_run_id(folder: Path, names: list[str], model: str) -> str:
    """Hash note contents, both prompts, and model name into a stable run id."""
    digest = hashlib.sha256()
    _update_digest(digest, b"yearscope-summary-run-v1")
    _update_digest(digest, model.encode("utf-8"))
    _update_digest(digest, MONTH_SUMMARY_SYSTEM_PROMPT.encode("utf-8"))
    _update_digest(digest, YEAR_REVIEW_SYSTEM_PROMPT.encode("utf-8"))

    for name in sorted(names):
        name_bytes = name.encode("utf-8")
        note_digest = hashlib.sha256()
        with (folder / name).open("rb") as note_file:
            _hash_file(note_file, note_digest)
        _update_digest(digest, name_bytes)
        _update_digest(digest, note_digest.digest())

    return digest.hexdigest()


def _update_digest(digest: _Hash, value: bytes) -> None:
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


def _hash_file(file: BinaryIO, digest: _Hash) -> None:
    while chunk := file.read(64 * 1024):
        digest.update(chunk)


def clear_run_store(root: Path) -> None:
    """Remove a single run's stored summaries, if present."""
    if root.is_symlink() or not root.is_dir():
        if root.exists() or root.is_symlink():
            root.unlink()
        return
    shutil.rmtree(root)


@dataclass(frozen=True)
class MonthlySummaryStore:
    """Monthly summaries belonging to one set of review inputs."""

    root: Path

    def get(self, year: int, month: int) -> str | None:
        """Return the stored summary, or None when no summary exists."""
        path = self._path(year, month)
        try:
            text = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        if not text:
            raise ValueError(f"stored monthly summary is empty: {path}")
        return text

    def put(self, year: int, month: int, summary: str) -> None:
        """Persist a non-empty summary for one month."""
        text = summary.strip()
        if not text:
            raise ValueError("cannot store an empty summary")
        path = self._path(year, month)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(path)

    def _path(self, year: int, month: int) -> Path:
        return self.root / str(year) / f"{month:02d}.md"
