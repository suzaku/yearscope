from pathlib import Path

import pytest

from yearly_review.cli import main


class TestMain:
    def test_writes_month_counts(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        folder = tmp_path / "notes"
        folder.mkdir()
        (folder / "2026-01-03_Sat.md").write_text("hello world", encoding="utf-8")
        (folder / "2026-01-04_Sun.md").write_text("more words", encoding="utf-8")
        (folder / "2026-03-01_Sun.md").write_text("march note", encoding="utf-8")
        (folder / "2025-12-31_Wed.md").write_text("last year", encoding="utf-8")
        output = tmp_path / "review.md"

        code = main(["2026", str(folder), "-o", str(output)])

        assert code == 0
        text = output.read_text(encoding="utf-8")
        assert text == (
            "# 2026 daily notes\n"
            "\n"
            "## January\n"
            "2 notes\n"
            "\n"
            "## March\n"
            "1 note\n"
        )
        assert "hello" not in text
        assert "last year" not in text
        captured = capsys.readouterr()
        assert "Collected 3 daily notes for 2026" in captured.err
        assert f"Wrote {output}" in captured.err

    def test_prints_summary_to_stdout(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / "2026-01-03_Sat.md").write_text("hello", encoding="utf-8")

        code = main(["2026", str(tmp_path)])

        assert code == 0
        captured = capsys.readouterr()
        assert "## January\n1 note\n" in captured.out
        assert "hello" not in captured.out
        assert "Collected 1 daily note for 2026" in captured.err

    def test_reports_when_no_notes(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = main(["2026", str(tmp_path)])

        assert code == 0
        captured = capsys.readouterr()
        assert "_No daily notes found._" in captured.out
        assert "Collected 0 daily notes for 2026" in captured.err

    def test_missing_folder(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        missing = tmp_path / "missing"

        code = main(["2026", str(missing)])

        assert code == 2
        assert f"folder not found: {missing}" in capsys.readouterr().err

    def test_rejects_file_as_folder(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        notes = tmp_path / "notes.md"
        notes.write_text("x", encoding="utf-8")

        code = main(["2026", str(notes)])

        assert code == 2
        assert "not a folder" in capsys.readouterr().err

    def test_rejects_year_out_of_range(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["10000", str(tmp_path)])
        assert exc.value.code == 2
