import pytest

from yearly_review.prompts import (
    MONTH_SUMMARY_SYSTEM_PROMPT,
    YEAR_REVIEW_SYSTEM_PROMPT,
    read_prompt,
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

    def test_loads_year_review(self) -> None:
        text = read_prompt("year_review.md")
        assert text
        assert text == text.strip()
        assert text == YEAR_REVIEW_SYSTEM_PROMPT

    def test_strips_surrounding_whitespace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "yearly_review.prompts.files",
            lambda package: _PromptRoot("\n  keep this\n"),
        )
        assert read_prompt("custom.md") == "keep this"

    def test_rejects_an_empty_file(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "yearly_review.prompts.files",
            lambda package: _PromptRoot(" \n\t"),
        )
        with pytest.raises(ValueError, match="blank.md"):
            read_prompt("blank.md")

    def test_rejects_a_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            read_prompt("missing.md")
