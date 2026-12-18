import hashlib
from importlib.resources import files

import pytest

from yearly_review.prompts import (
    MONTH_SUMMARY_SYSTEM_PROMPT,
    YEAR_REVIEW_SYSTEM_PROMPT,
    month_summary_prompt_checksum,
    prompt_checksum,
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


class _PromptBytes:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def read_bytes(self) -> bytes:
        return self.data


class _PromptBytesRoot:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def joinpath(self, name: str) -> _PromptBytes:
        return _PromptBytes(self.data)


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


class TestPromptChecksum:
    def test_hashes_raw_file_bytes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "yearly_review.prompts.files",
            lambda package: _PromptBytesRoot(b"\nhello\n"),
        )
        assert prompt_checksum("custom.md") == hashlib.sha256(b"\nhello\n").hexdigest()
        assert prompt_checksum("custom.md") != hashlib.sha256(b"hello").hexdigest()


class TestMonthSummaryPromptChecksum:
    def test_matches_the_packaged_month_summary_file(self) -> None:
        month_summary = files("yearly_review.prompts").joinpath("month_summary.md").read_bytes()
        year_review = files("yearly_review.prompts").joinpath("year_review.md").read_bytes()

        assert month_summary_prompt_checksum() == hashlib.sha256(month_summary).hexdigest()
        assert month_summary_prompt_checksum() != hashlib.sha256(year_review).hexdigest()

    def test_does_not_reread_the_prompt_file(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(package: str) -> object:
            raise AssertionError(f"reread prompt files via {package}")

        monkeypatch.setattr("yearly_review.prompts.files", fail)

        assert month_summary_prompt_checksum() == hashlib.sha256(
            files("yearly_review.prompts").joinpath("month_summary.md").read_bytes()
        ).hexdigest()
