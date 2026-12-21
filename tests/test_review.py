import json

import pytest

from yearscope.prompts import YEAR_REVIEW_SYSTEM_PROMPT, render_system_prompt
from yearscope.review import (
    complete_year_review,
    format_month_summaries,
    render_year_review,
    review_year,
)
from yearscope.summarize import MonthSummary, render_month_summaries


class _FakeReviewer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, *, year: int, summaries: str) -> str:
        self.calls.append({"year": year, "summaries": summaries})
        return f"review of {year}"


class TestFormatMonthSummaries:
    def test_encodes_objects_as_a_json_array(self) -> None:
        text = format_month_summaries(
            [
                MonthSummary(month=1, summary='{"month": "2026-01", "people": []}\n'),
                MonthSummary(
                    month=3,
                    summary='\n{"month": "2026-03", "people": [{"name": "Ada"}]}\n',
                ),
            ]
        )

        assert json.loads(text) == [
            {"month": "2026-01", "people": []},
            {"month": "2026-03", "people": [{"name": "Ada"}]},
        ]
        assert text == json.dumps(json.loads(text), ensure_ascii=False, indent=2)

    def test_preserves_non_ascii_text(self) -> None:
        text = format_month_summaries(
            [MonthSummary(month=1, summary='{"note": "庭を始めた"}')]
        )

        assert "庭を始めた" in text
        assert json.loads(text) == [{"note": "庭を始めた"}]

    def test_rejects_invalid_json(self) -> None:
        with pytest.raises(ValueError, match="January is not valid JSON"):
            format_month_summaries([MonthSummary(month=1, summary="shipped the draft")])

    def test_rejects_a_json_value_that_is_not_an_object(self) -> None:
        with pytest.raises(ValueError, match="March is not a JSON object"):
            format_month_summaries([MonthSummary(month=3, summary="[]")])


class TestReviewYear:
    def test_sends_formatted_summaries_to_the_model(self) -> None:
        summaries = [
            MonthSummary(month=3, summary='{"events": ["Started the garden."]}'),
            MonthSummary(month=1, summary='{"events": ["Shipped the draft."]}'),
        ]
        fake = _FakeReviewer()

        result = review_year(2026, summaries, fake)

        assert result == "review of 2026"
        assert fake.calls == [
            {
                "year": 2026,
                "summaries": format_month_summaries(summaries),
            }
        ]

    def test_omits_blank_summaries(self) -> None:
        fake = _FakeReviewer()
        kept = MonthSummary(month=3, summary='{"events": ["Started the garden."]}')
        summaries = [
            MonthSummary(month=1, summary="  \n"),
            kept,
        ]

        review_year(2026, summaries, fake)

        assert fake.calls[0]["summaries"] == format_month_summaries([kept])

    def test_rejects_a_summary_that_is_not_json(self) -> None:
        fake = _FakeReviewer()

        with pytest.raises(ValueError, match="January is not valid JSON"):
            review_year(2026, [MonthSummary(month=1, summary="hello")], fake)

        assert fake.calls == []

    def test_rejects_summaries_without_text(self) -> None:
        with pytest.raises(ValueError, match="nothing to review"):
            review_year(2026, [], _FakeReviewer())
        with pytest.raises(ValueError, match="nothing to review"):
            review_year(2026, [MonthSummary(month=1, summary=" \n")], _FakeReviewer())

    def test_requires_a_reviewer_when_summaries_have_text(self) -> None:
        with pytest.raises(ValueError, match="reviewer is required"):
            review_year(2026, [MonthSummary(month=1, summary="hello")], None)

    def test_rejects_a_blank_model_review(self) -> None:
        def blank(*, year: int, summaries: str) -> str:
            return "  "

        with pytest.raises(ValueError, match="empty review for 2026"):
            review_year(2026, [MonthSummary(month=1, summary='{"ok": true}')], blank)

    def test_strips_the_model_review(self) -> None:
        def padded(*, year: int, summaries: str) -> str:
            return "\nkept the thread\n"

        assert (
            review_year(2026, [MonthSummary(month=1, summary='{"ok": true}')], padded)
            == "kept the thread"
        )


class TestRenderYearReview:
    def test_renders_a_section_without_summaries(self) -> None:
        assert render_year_review(2026, "A quiet year.\n") == (
            "# 2026 year review\n\nA quiet year.\n"
        )

    def test_appends_after_monthly_summaries(self) -> None:
        summaries = [
            MonthSummary(month=1, summary="Shipped the draft."),
            MonthSummary(month=3, summary="Started the garden."),
        ]
        document = (
            render_month_summaries(2026, summaries)
            + "\n"
            + render_year_review(2026, "A quiet year.")
        )
        assert document == (
            "# 2026 monthly summaries\n"
            "\n"
            "## January\n"
            "Shipped the draft.\n"
            "\n"
            "## March\n"
            "Started the garden.\n"
            "\n"
            "# 2026 year review\n"
            "\n"
            "A quiet year.\n"
        )


class TestCompleteYearReview:
    def test_calls_language_model_with_system_and_summaries(self) -> None:
        calls: list[dict[str, str]] = []

        class FakeLM:
            def complete(self, *, system: str, user: str) -> str:
                calls.append({"system": system, "user": user})
                return "year review"

        rendered = render_system_prompt(YEAR_REVIEW_SYSTEM_PROMPT, "Japanese")
        payload = '[\n  {"month": "2026-01"}\n]'
        result = complete_year_review(
            FakeLM(), year=2026, summaries=payload, system=rendered
        )

        assert result == "year review"
        assert len(calls) == 1
        assert calls[0]["system"] == rendered
        assert calls[0]["system"] != YEAR_REVIEW_SYSTEM_PROMPT
        assert "{OUTPUT_LANGUAGE}" not in calls[0]["system"]
        assert "Year: 2026" in calls[0]["user"]
        assert payload in calls[0]["user"]
