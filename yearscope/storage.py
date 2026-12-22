"""Persistent monthly summaries for one model, language, and prompts."""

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
from typing import Protocol, TextIO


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
_MONTH_FILE = re.compile(r"(?:0[1-9]|1[0-2])\.md")


def summary_run_id(
    model: str,
    *,
    year: int,
    language: str,
    month_prompt: str,
    year_prompt: str,
) -> str:
    """Return a readable directory name for one model, language, and prompts.

    The name is the year, a slug of the model, a slug of the language, and a
    short digest of the model name and both rendered prompts. Note contents
    are not included.
    """
    return _directory_name(
        year,
        model,
        language,
        _prompt_digest(model, month_prompt=month_prompt, year_prompt=year_prompt),
    )


def locate_run_store(
    root: Path,
    model: str,
    *,
    year: int,
    language: str,
    month_prompt: str,
    year_prompt: str,
) -> tuple[Path, str]:
    """Return the directory for this model and prompts, and its digest.

    The directory name uses a short digest of the model and rendered prompts,
    not the notes. A directory already labeled with a different digest is left
    alone, and the full digest is used as the suffix instead. An unlabeled
    directory is reused.
    """
    digest = _prompt_digest(model, month_prompt=month_prompt, year_prompt=year_prompt)
    path = root / _directory_name(year, model, language, digest)
    labeled = _read_label_digest(path)
    if labeled is not None and labeled != digest:
        path = root / _directory_name(year, model, language, digest, full=True)
        labeled = _read_label_digest(path)
        if labeled is not None and labeled != digest:
            meta = path / "meta.json"
            raise ValueError(f"stored run label does not match its directory: {meta}")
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

    Replaces any existing label. The notes folder is stored with forward
    slashes so a label written on Windows matches one written elsewhere. It
    is not part of the cache identity, so the last writer wins. Summary
    files in the directory are left unchanged.
    """
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "language": language,
        "folder": folder.as_posix(),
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


def _prompt_digest(
    model: str,
    *,
    month_prompt: str,
    year_prompt: str,
) -> str:
    """Hash the model name and both rendered prompts."""
    digest = hashlib.sha256()
    _update_digest(digest, model.encode("utf-8"))
    _update_digest(digest, month_prompt.encode("utf-8"))
    _update_digest(digest, year_prompt.encode("utf-8"))
    return digest.hexdigest()


def _run_prefix(year: int, model: str, language: str) -> str:
    """Return ``{year}__{model}__{language}__``."""
    model_slug = _slug(model, _MODEL_SLUG_LIMIT) or "no-model"
    language_slug = _slug(language, _LANGUAGE_SLUG_LIMIT) or "no-language"
    return f"{year}__{model_slug}__{language_slug}__"


def _directory_name(
    year: int,
    model: str,
    language: str,
    digest: str,
    *,
    full: bool = False,
) -> str:
    """Return ``{year}__{model}__{language}__{digest}``."""
    suffix = digest if full else digest[:_SHORT_DIGEST_LENGTH]
    return f"{_run_prefix(year, model, language)}{suffix}"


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


def clear_run_store(root: Path) -> None:
    """Remove a single run's stored summaries, if present."""
    if root.is_symlink() or not root.is_dir():
        if root.exists() or root.is_symlink():
            root.unlink()
        return
    shutil.rmtree(root)


def adopt_legacy_summaries(
    root: Path,
    destination: Path,
    *,
    year: int,
    model: str,
    language: str,
) -> None:
    """Move stored months from older note-checksum folders into ``destination``.

    Those folders were named with a checksum of the notes. Notes are not part
    of the cache identity, so the files still belong to this configuration.
    The destination wins when it already has a month. Other copies are removed.
    """
    sources = _legacy_sources(
        root, destination, year=year, model=model, language=language
    )
    if not sources:
        return
    best = max(
        sources,
        key=lambda path: (len(_month_files(path)), path.stat().st_mtime),
    )
    destination.mkdir(parents=True, exist_ok=True)
    for source in sources:
        for month_file in _month_files(source):
            target = destination / month_file.name
            if source == best and not target.exists():
                month_file.replace(target)
            else:
                month_file.unlink()
        _remove_if_only_label(source)


def discard_configuration(
    root: Path,
    destination: Path,
    *,
    year: int,
    model: str,
    language: str,
) -> None:
    """Remove every stored run for this year, model, and language."""
    clear_run_store(destination)
    for source in _legacy_sources(
        root, destination, year=year, model=model, language=language, months_only=False
    ):
        clear_run_store(source)


def _legacy_sources(
    root: Path,
    destination: Path,
    *,
    year: int,
    model: str,
    language: str,
    months_only: bool = True,
) -> list[Path]:
    """Return older folders for this configuration, ignoring symlinks."""
    if root.is_symlink() or not root.is_dir():
        return []
    prefix = _run_prefix(year, model, language)
    found: list[Path] = []
    for child in root.iterdir():
        if child == destination or child.is_symlink() or not child.is_dir():
            continue
        if not child.name.startswith(prefix):
            continue
        if not _matches_configuration(child, model, language):
            continue
        if months_only and not _month_files(child):
            continue
        found.append(child)
    return found


def _month_files(path: Path) -> list[Path]:
    """Return stored month summaries directly inside ``path``."""
    return sorted(
        child
        for child in path.iterdir()
        if not child.is_symlink()
        and child.is_file()
        and _MONTH_FILE.fullmatch(child.name)
    )


def _matches_configuration(path: Path, model: str, language: str) -> bool:
    """Return whether a run label records this model and language."""
    try:
        loaded = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(loaded, dict):
        return False
    return loaded.get("model") == model and loaded.get("language") == language


def _remove_if_only_label(path: Path) -> None:
    """Delete a legacy folder once its month files have been moved."""
    names = {child.name for child in path.iterdir()}
    if names <= {"meta.json"}:
        clear_run_store(path)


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
    """Monthly summaries belonging to one model, language, and prompts."""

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
