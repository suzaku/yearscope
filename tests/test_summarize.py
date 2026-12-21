from pathlib import Path

import pytest
from pyfakefs.fake_filesystem import FakeFilesystem

from yearscope.prompts import MONTH_SUMMARY_SYSTEM_PROMPT, render_system_prompt
from yearscope.summarize import (
    MonthSummary,
    complete_month_summary,
    format_month_notes,
    load_month_notes,
    render_month_summaries,
    render_month_update,
    summarize_month,
    summarize_months,
)


class _FakeSummarizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, *, year: int, month: str, notes: str) -> str:
        self.calls.append({"year": year, "month": month, "notes": notes})
        return f"summary of {month}"


class TestFormatMonthNotes:
    def test_heads_each_note_with_its_filename(self) -> None:
        text = format_month_notes(
            [
                ("2026-01-03_Sat.md", "shipped the draft\n"),
                ("2026-01-04_Sun.md", "\nrested\n"),
            ]
        )
        assert text == (
            "## 2026-01-03_Sat.md\n"
            "shipped the draft\n"
            "\n"
            "## 2026-01-04_Sun.md\n"
            "rested"
        )

    def test_keeps_a_heading_for_a_blank_note(self) -> None:
        assert format_month_notes([("2026-01-03_Sat.md", " \n")]) == "## 2026-01-03_Sat.md"


class TestLoadMonthNotes:
    def test_reads_groups_in_order(self, fs: FakeFilesystem) -> None:
        folder = Path("/notes")
        fs.create_file(folder / "2026-01-03_Sat.md", contents="earlier", encoding="utf-8")
        fs.create_file(folder / "2026-03-02_Mon.md", contents="later", encoding="utf-8")

        assert list(
            load_month_notes(
                folder,
                [(3, ["2026-03-02_Mon.md"]), (1, ["2026-01-03_Sat.md"])],
            )
        ) == [
            (3, [("2026-03-02_Mon.md", "later")]),
            (1, [("2026-01-03_Sat.md", "earlier")]),
        ]

    def test_reads_one_month_at_a_time(self, fs: FakeFilesystem) -> None:
        folder = Path("/notes")
        fs.create_file(folder / "2026-01-03_Sat.md", contents="earlier", encoding="utf-8")
        pending = load_month_notes(
            folder,
            [(1, ["2026-01-03_Sat.md"]), (3, ["2026-03-02_Mon.md"])],
        )

        assert next(pending) == (1, [("2026-01-03_Sat.md", "earlier")])
        with pytest.raises(FileNotFoundError):
            next(pending)


class TestSummarizeMonth:
    def test_sends_formatted_notes_to_the_model(self) -> None:
        notes = [
            ("2026-01-03_Sat.md", "shipped the draft"),
            ("2026-01-04_Sun.md", "rested"),
        ]
        fake = _FakeSummarizer()

        result = summarize_month(2026, 1, notes, fake)

        assert result == MonthSummary(month=1, summary="summary of January")
        assert fake.calls == [
            {
                "year": 2026,
                "month": "January",
                "notes": format_month_notes(notes),
            }
        ]

    def test_rejects_blank_notes(self) -> None:
        with pytest.raises(ValueError, match="nothing to summarize"):
            summarize_month(2026, 3, [("2026-03-01_Sun.md", " \n")], _FakeSummarizer())

    def test_requires_a_summarizer_when_notes_have_text(self) -> None:
        with pytest.raises(ValueError, match="summarizer is required"):
            summarize_month(2026, 1, [("2026-01-03_Sat.md", "hello")], None)

    def test_rejects_a_blank_model_summary(self) -> None:
        def blank(**kwargs: object) -> str:
            return "  "

        with pytest.raises(ValueError, match="empty summary for January"):
            summarize_month(2026, 1, [("2026-01-03_Sat.md", "hello")], blank)


class TestSummarizeMonths:
    def test_summarizes_text_months_in_order(self) -> None:
        months = [
            (1, [("2026-01-03_Sat.md", "hello"), ("2026-01-04_Sun.md", "more")]),
            (2, [("2026-02-01_Sun.md", "   ")]),
            (3, [("2026-03-01_Sun.md", "garden")]),
        ]
        fake = _FakeSummarizer()

        result = summarize_months(2026, months, fake)

        assert [item.month for item in result] == [1, 3]
        assert [call["month"] for call in fake.calls] == ["January", "March"]

    def test_yields_a_month_before_starting_the_next(self) -> None:
        calls: list[str] = []

        def summarize(*, year: int, month: str, notes: str) -> str:
            calls.append(month)
            if month != "January":
                raise RuntimeError("next month")
            return "summary of January"

        months = [
            (1, [("2026-01-03_Sat.md", "hello")]),
            (2, [("2026-02-01_Sun.md", "   ")]),
            (3, [("2026-03-01_Sun.md", "garden")]),
        ]
        pending = summarize_months(2026, months, summarize)

        assert next(pending) == MonthSummary(month=1, summary="summary of January")
        assert calls == ["January"]
        with pytest.raises(RuntimeError, match="next month"):
            next(pending)
        assert calls == ["January", "March"]


class TestRenderMonthUpdate:
    def test_matches_a_finished_document(self) -> None:
        summaries = [
            MonthSummary(month=1, summary="Shipped the draft.\n"),
            MonthSummary(month=3, summary="Started the garden."),
        ]
        streamed = "".join(
            render_month_update(2026, item, first=index == 0)
            for index, item in enumerate(summaries)
        )
        assert streamed == render_month_summaries(2026, summaries)


class TestRenderMonthSummaries:
    def test_renders_summaries_without_note_text(self) -> None:
        document = render_month_summaries(
            2026,
            [
                MonthSummary(month=1, summary="Shipped the draft.\n"),
                MonthSummary(month=3, summary="Started the garden."),
            ],
        )
        assert document == (
            "# 2026 monthly summaries\n"
            "\n"
            "## January\n"
            "Shipped the draft.\n"
            "\n"
            "## March\n"
            "Started the garden.\n"
        )
        assert "2026-01-03_Sat.md" not in document

    def test_when_empty(self) -> None:
        assert (
            render_month_summaries(2026, [])
            == "# 2026 monthly summaries\n\n_No daily notes found._\n"
        )


class TestCompleteMonthSummary:
    def test_calls_language_model_with_system_and_month_notes(self) -> None:
        calls: list[dict[str, str]] = []

        class FakeLM:
            def complete(self, *, system: str, user: str) -> str:
                calls.append({"system": system, "user": user})
                return "monthly summary"

        rendered = render_system_prompt(MONTH_SUMMARY_SYSTEM_PROMPT, "Japanese")
        result = complete_month_summary(
            FakeLM(),
            year=2026,
            month="January",
            notes="## 2026-01-03_Sat.md\nhi",
            system=rendered,
        )

        assert result == "monthly summary"
        assert len(calls) == 1
        assert calls[0]["system"] == rendered
        assert calls[0]["system"] != MONTH_SUMMARY_SYSTEM_PROMPT
        assert "{OUTPUT_LANGUAGE}" not in calls[0]["system"]
        assert "Year: 2026" in calls[0]["user"]
        assert "Month: January" in calls[0]["user"]
        assert "## 2026-01-03_Sat.md\nhi" in calls[0]["user"]
