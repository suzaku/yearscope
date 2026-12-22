"""Persistent monthly summaries for identical review inputs."""

import hashlib
import json
import os
import re
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Protocol, TextIO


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


_MODEL_SLUG_LIMIT = 48
_LANGUAGE_SLUG_LIMIT = 24
_SHORT_DIGEST_LENGTH = 12


def summary_run_id(
    folder: Path,
    names: list[str],
    model: str,
    *,
    year: int,
    language: str,
    month_prompt: str,
    year_prompt: str,
) -> str:
    """Return a readable directory name for one set of review inputs.

    The name is the year, a slug of the model, a slug of the language, and a
    short digest of the note names and contents, both rendered prompts, and
    the model name.
    """
    return _directory_name(
        year,
        model,
        language,
        _content_digest(
            folder,
            names,
            model,
            month_prompt=month_prompt,
            year_prompt=year_prompt,
        ),
    )


def locate_run_store(
    root: Path,
    folder: Path,
    names: list[str],
    model: str,
    *,
    year: int,
    language: str,
    month_prompt: str,
    year_prompt: str,
) -> tuple[Path, str]:
    """Return the directory for these inputs and its content digest.

    The directory name uses a short digest. A directory already labeled with
    a different digest is left alone, and the full digest is used as the
    suffix instead. An unlabeled directory is reused.
    """
    digest = _content_digest(
        folder,
        names,
        model,
        month_prompt=month_prompt,
        year_prompt=year_prompt,
    )
    path = root / _directory_name(year, model, language, digest)
    labeled = _read_label_digest(path)
    if labeled is not None and labeled != digest:
        path = root / _directory_name(year, model, language, digest, full=True)
        labeled = _read_label_digest(path)
        if labeled is not None and labeled != digest:
            meta = path / "meta.json"
            raise ValueError(
                f"stored run label does not match its directory: {meta}"
            )
    return path, digest


def write_run_label(
    path: Path,
    *,
    model: str,
    language: str,
    folder: Path,
    notes: int,
    digest: str,
) -> None:
    """Record the model, language, notes folder, and digest for a run.

    Replaces any existing label. The notes folder is not part of the cache
    identity, so the last writer wins. Summary files in the directory are
    left unchanged.
    """
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "language": language,
        "folder": str(folder),
        "notes": notes,
        "digest": digest,
        "updated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    temporary = path / "meta.json.tmp"
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path / "meta.json")


def _content_digest(
    folder: Path,
    names: list[str],
    model: str,
    *,
    month_prompt: str,
    year_prompt: str,
) -> str:
    """Hash note contents, both rendered prompts, and the model name."""
    digest = hashlib.sha256()
    _update_digest(digest, model.encode("utf-8"))
    _update_digest(digest, month_prompt.encode("utf-8"))
    _update_digest(digest, year_prompt.encode("utf-8"))

    for name in sorted(names):
        name_bytes = name.encode("utf-8")
        note_digest = hashlib.sha256()
        with (folder / name).open("rb") as note_file:
            _hash_file(note_file, note_digest)
        _update_digest(digest, name_bytes)
        _update_digest(digest, note_digest.digest())

    return digest.hexdigest()


def _directory_name(
    year: int,
    model: str,
    language: str,
    digest: str,
    *,
    full: bool = False,
) -> str:
    """Return ``{year}__{model}__{language}__{digest}``."""
    model_slug = _slug(model, _MODEL_SLUG_LIMIT) or "no-model"
    language_slug = _slug(language, _LANGUAGE_SLUG_LIMIT) or "no-language"
    suffix = digest if full else digest[:_SHORT_DIGEST_LENGTH]
    return f"{year}__{model_slug}__{language_slug}__{suffix}"


def _slug(value: str, limit: int) -> str:
    """Return a filesystem-safe piece of a run directory name."""
    translated = [
        char if char.isalnum() or char in "._-" else "-" for char in value.strip()
    ]
    slug = re.sub(r"-{2,}", "-", "".join(translated))
    slug = re.sub(r"_{2,}", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-._")
    return slug[:limit].strip("-._")


def _read_label_digest(path: Path) -> str | None:
    """Return the digest stored beside a run, or None when unlabeled."""
    meta = path / "meta.json"
    try:
        text = meta.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"stored run label is not valid JSON: {meta}") from exc
    digest = loaded.get("digest") if isinstance(loaded, dict) else None
    if not isinstance(digest, str) or not digest:
        raise ValueError(f"stored run label is missing a digest: {meta}")
    return digest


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

    def get(self, month: int) -> str | None:
        """Return the stored summary, or None when no summary exists."""
        path = self._path(month)
        try:
            text = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        if not text:
            raise ValueError(f"stored monthly summary is empty: {path}")
        return text

    def put(self, month: int, summary: str) -> None:
        """Persist a non-empty summary for one month."""
        text = summary.strip()
        if not text:
            raise ValueError("cannot store an empty summary")
        with self.writing(month) as draft:
            draft.write(text)

    @contextmanager
    def writing(self, month: int) -> Iterator[SummaryDraft]:
        """Stream one summary to a temporary file, then publish it.

        The stored file is replaced only after the stream finishes. An interrupt
        or crash leaves that file unchanged, so a later run does not reuse a
        partial summary.
        """
        path = self._path(month)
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

    def _path(self, month: int) -> Path:
        return self.root / f"{month:02d}.md"
