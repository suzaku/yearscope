from pathlib import Path

import pytest
from pyfakefs.fake_filesystem import FakeFilesystem

from yearly_review.notes import (
    filter_daily_note_names,
    group_daily_note_names,
    list_daily_note_names,
    read_daily_notes,
)


class TestFilterDailyNoteNames:
    @pytest.mark.parametrize(
        "name",
        [
            "2025-01-03.md",
            "2026-01-03.txt",
            "2026-01-03.MD",
            "2026-01-03.md ",
            " 2026-01-03.md",
            "2026-13-01.md",
            "2026-00-01.md",
            "2026-01-00.md",
            "2026-02-29.md",
            "2026-04-31.md",
            "notes.md",
        ],
    )
    def test_ignores_non_notes(self, name: str) -> None:
        assert filter_daily_note_names([name, "2026-01-03.md"], 2026) == ["2026-01-03.md"]

    @pytest.mark.parametrize(
        "name",
        [
            "2026-01-03.md",
            "2026-12-31.md",
            "2026-01-03_Sat.md",
            "2026-01-03_Saturday.md",
            "2026-01-03_Foo.md",
        ],
    )
    def test_accepts_daily_notes(self, name: str) -> None:
        assert filter_daily_note_names([name], 2026) == [name]

    def test_keeps_only_requested_year(self) -> None:
        names = ["2024-02-29.md", "2026-01-03.md", "2027-01-01.md"]
        assert filter_daily_note_names(names, 2024) == ["2024-02-29.md"]
        assert filter_daily_note_names(names, 2026) == ["2026-01-03.md"]
        assert filter_daily_note_names(names, 2028) == []

    def test_keeps_input_order(self) -> None:
        names = ["2026-12-31.md", "2026-01-03.md", "notes.md", "2026-02-01.md"]
        assert filter_daily_note_names(names, 2026) == [
            "2026-12-31.md",
            "2026-01-03.md",
            "2026-02-01.md",
        ]

    def test_includes_leap_day(self) -> None:
        assert filter_daily_note_names(["2024-02-29.md"], 2024) == ["2024-02-29.md"]


class TestGroupDailyNoteNames:
    def test_by_month(self) -> None:
        names = [
            "2026-03-02.md",
            "2026-01-15.md",
            "2026-01-03.md",
            "2026-01-03_Sat.md",
        ]
        assert group_daily_note_names(names) == [
            (1, ["2026-01-03.md", "2026-01-03_Sat.md", "2026-01-15.md"]),
            (3, ["2026-03-02.md"]),
        ]

    def test_sorts_by_date_then_name(self) -> None:
        names = ["2026-12-31.md", "2026-01-03_Sat.md", "2026-01-03.md", "2026-02-01.md"]
        assert group_daily_note_names(names) == [
            (1, ["2026-01-03.md", "2026-01-03_Sat.md"]),
            (2, ["2026-02-01.md"]),
            (12, ["2026-12-31.md"]),
        ]

    def test_empty(self) -> None:
        assert group_daily_note_names([]) == []

    def test_leap_day(self) -> None:
        assert group_daily_note_names(["2024-02-29.md"]) == [(2, ["2024-02-29.md"])]


class TestListDailyNoteNames:
    def test_reads_only_files_in_folder(self, fs: FakeFilesystem) -> None:
        folder = Path("/notes")
        fs.create_file(folder / "2026-03-02.md", contents="later", encoding="utf-8")
        fs.create_file(folder / "2026-01-03.md", contents="earlier", encoding="utf-8")
        fs.create_file(folder / "2025-01-03.md", contents="other year", encoding="utf-8")
        fs.create_file(folder / "2026-01-04_Sun.md", contents="custom", encoding="utf-8")
        fs.create_file(folder / "README.md", contents="nope", encoding="utf-8")
        fs.create_file(folder / "nested" / "2026-06-01.md", contents="nested", encoding="utf-8")
        fs.create_dir(folder / "2026-07-01.md")

        assert sorted(list_daily_note_names(folder, 2026)) == [
            "2026-01-03.md",
            "2026-01-04_Sun.md",
            "2026-03-02.md",
        ]

    def test_empty_folder(self, fs: FakeFilesystem) -> None:
        folder = Path("/notes")
        fs.create_dir(folder)
        assert list_daily_note_names(folder, 2026) == []

    def test_accepts_string_path(self, fs: FakeFilesystem) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="x", encoding="utf-8")
        assert list_daily_note_names("/notes", 2026) == ["2026-01-03.md"]

    def test_missing_folder(self, fs: FakeFilesystem) -> None:
        with pytest.raises(FileNotFoundError):
            list_daily_note_names(Path("/notes/missing"), 2026)


class TestReadDailyNotes:
    def test_reads_named_files_in_order(self, fs: FakeFilesystem) -> None:
        folder = Path("/notes")
        fs.create_file(folder / "2026-01-04_Sun.md", contents="later\n", encoding="utf-8")
        fs.create_file(folder / "2026-01-03_Sat.md", contents="earlier", encoding="utf-8")
        fs.create_file(folder / "ignored.md", contents="nope", encoding="utf-8")

        assert read_daily_notes(
            folder,
            ["2026-01-03_Sat.md", "2026-01-04_Sun.md"],
        ) == [
            ("2026-01-03_Sat.md", "earlier"),
            ("2026-01-04_Sun.md", "later\n"),
        ]

    def test_missing_file(self, fs: FakeFilesystem) -> None:
        fs.create_dir("/notes")
        with pytest.raises(FileNotFoundError):
            read_daily_notes("/notes", ["2026-01-03_Sat.md"])

    def test_rejects_non_utf8(self, fs: FakeFilesystem) -> None:
        fs.create_file("/notes/2026-01-03_Sat.md", contents=b"\xff")
        with pytest.raises(ValueError, match="not valid UTF-8"):
            read_daily_notes("/notes", ["2026-01-03_Sat.md"])
