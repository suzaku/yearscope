"""Persistent monthly summaries for identical review inputs."""

import hashlib
import os
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, TextIO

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


class SummaryDraft:
    """Incremental summary text published only when the stream finishes."""

    def __init__(self, path: Path, temporary: Path) -> None:
        self.received = False
        self._path = path
        self._temporary = temporary
        self._file: TextIO | None = temporary.open("w", encoding="utf-8")

    def write(self, text: str) -> None:
        """Append streamed text. Does not publish the summary."""
        if not text or self._file is None:
            return
        self._file.write(text)
        self._file.flush()
        self.received = True

    def reset(self) -> None:
        """Discard text from a failed attempt before retrying the stream."""
        if self._file is None:
            return
        self._file.seek(0)
        self._file.truncate()
        self.received = False

    def abort(self) -> None:
        """Drop the temporary file without touching the stored summary."""
        self._close()
        self._temporary.unlink(missing_ok=True)

    def commit(self) -> None:
        """Publish the temporary file, replacing any stored summary."""
        self._close()
        try:
            text = self._temporary.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            text = ""
        if not text:
            self._temporary.unlink(missing_ok=True)
            raise ValueError("cannot store an empty summary")
        self._temporary.write_text(text + "\n", encoding="utf-8")
        self._temporary.replace(self._path)

    def _close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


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
        with self.writing(year, month) as draft:
            draft.write(text)

    @contextmanager
    def writing(self, year: int, month: int) -> Iterator[SummaryDraft]:
        """Stream one summary to a temporary file, then publish it.

        The stored file is replaced only after the stream finishes. An interrupt
        or crash leaves that file unchanged, so a later run does not reuse a
        partial summary.
        """
        path = self._path(year, month)
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = SummaryDraft(path, path.with_suffix(".md.tmp"))
        try:
            yield draft
        except BaseException:
            draft.abort()
            raise
        try:
            draft.commit()
        except BaseException:
            draft.abort()
            raise

    def _path(self, year: int, month: int) -> Path:
        return self.root / str(year) / f"{month:02d}.md"
