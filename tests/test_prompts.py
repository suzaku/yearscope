import pytest

from yearscope.prompts import (
    MONTH_SUMMARY_SYSTEM_PROMPT,
    YEAR_REVIEW_SYSTEM_PROMPT,
    read_prompt,
    render_system_prompt,
)


class _PromptFile:
    def __init__(self, text: str) -> None:
        self.text = text

    def read_text(self, *, encoding: str) -> str:
        assert encoding == "utf-8"
        return self.text


class _PromptRoot:
    def __init__(self, text: str) -> None:
        self.text = text

    def joinpath(self, name: str) -> _PromptFile:
        return _PromptFile(self.text)


class TestReadPrompt:
    def test_loads_month_summary(self) -> None:
        text = read_prompt("month_summary.md")
        assert text
        assert text == text.strip()
        assert text == MONTH_SUMMARY_SYSTEM_PROMPT
        assert text.count("{OUTPUT_LANGUAGE}") == 1
        assert "## Output language" in text

    def test_loads_year_review(self) -> None:
        text = read_prompt("year_review.md")
        assert text
        assert text == text.strip()
        assert text == YEAR_REVIEW_SYSTEM_PROMPT
        assert text.count("{OUTPUT_LANGUAGE}") == 1
        assert "## Output language" in text

    def test_strips_surrounding_whitespace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "yearscope.prompts.files",
            lambda package: _PromptRoot("\n  keep this\n"),
        )
        assert read_prompt("custom.md") == "keep this"

    def test_rejects_an_empty_file(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "yearscope.prompts.files",
            lambda package: _PromptRoot(" \n\t"),
        )
        with pytest.raises(ValueError, match="blank.md"):
            read_prompt("blank.md")

    def test_rejects_a_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            read_prompt("missing.md")


class TestRenderSystemPrompt:
    def test_replaces_the_placeholder(self) -> None:
        assert (
            render_system_prompt("Write in {OUTPUT_LANGUAGE}.", "Japanese")
            == "Write in Japanese."
        )

    def test_leaves_other_braces_unchanged(self) -> None:
        rendered = render_system_prompt(
            'Use {OUTPUT_LANGUAGE}.\n{"month": "YYYY-MM"}',
            "Japanese",
        )
        assert rendered == 'Use Japanese.\n{"month": "YYYY-MM"}'

    def test_renders_the_monthly_prompt_without_formatting_json(self) -> None:
        rendered = render_system_prompt(MONTH_SUMMARY_SYSTEM_PROMPT, "Japanese")
        assert "The required output language is: Japanese." in rendered
        assert "{OUTPUT_LANGUAGE}" not in rendered
        assert '"month": "YYYY-MM"' in rendered

    def test_renders_the_year_review_prompt(self) -> None:
        rendered = render_system_prompt(YEAR_REVIEW_SYSTEM_PROMPT, "zh-CN")
        assert "The required output language is: zh-CN." in rendered
        assert "{OUTPUT_LANGUAGE}" not in rendered
        assert "## Output language" in rendered

    def test_rejects_a_missing_placeholder(self) -> None:
        with pytest.raises(ValueError, match="exactly once"):
            render_system_prompt("no placeholder", "English")

    def test_rejects_a_repeated_placeholder(self) -> None:
        with pytest.raises(ValueError, match="exactly once"):
            render_system_prompt("{OUTPUT_LANGUAGE} {OUTPUT_LANGUAGE}", "English")

    def test_rejects_an_empty_language(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            render_system_prompt("Use {OUTPUT_LANGUAGE}.", "  ")

    def test_rejects_a_language_that_restores_the_placeholder(self) -> None:
        with pytest.raises(ValueError, match="still contains"):
            render_system_prompt("Language: {OUTPUT_LANGUAGE}.", "{OUTPUT_LANGUAGE}")
