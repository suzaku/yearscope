import json
from pathlib import Path

import pytest
from pyfakefs.fake_filesystem import FakeFilesystem

from yearscope.cli import (
    main,
    resolve_base_url,
    resolve_output_language,
    resolve_request_params,
)
from yearscope.prompts import (
    MONTH_SUMMARY_SYSTEM_PROMPT,
    YEAR_REVIEW_SYSTEM_PROMPT,
    render_system_prompt,
)
from yearscope.storage import summary_run_id


class _FakeSummarizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, *, year: int, month: str, notes: str) -> str:
        self.calls.append({"year": year, "month": month, "notes": notes})
        return _summary_text(month)


class _FakeReviewer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, *, year: int, summaries: str) -> str:
        self.calls.append({"year": year, "summaries": summaries})
        return f"review of {year}"


def _summary_text(month: str) -> str:
    """Return one fake monthly summary as a JSON object."""
    return json.dumps({"summary": f"summary of {month}"})


def _model_call(call):
    """Adapt a prompt callable to the (lm, **kwargs) functions the CLI calls."""

    def complete(lm: object, **kwargs: object) -> str:
        kwargs.pop("system", None)
        return call(**kwargs)

    return complete


def _clear_locale(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.delenv(key, raising=False)


def _stored_months(*months: int) -> list[Path]:
    """Return stored month summaries, optionally limited to those months."""
    wanted = {f"{month:02d}.md" for month in months}
    found = [
        path
        for path in Path("/yearscope").rglob("*.md")
        if len(path.name) == 5
        and path.name[:2].isdigit()
        and (not wanted or path.name in wanted)
    ]
    return sorted(found)


class TestMain:
    def test_writes_month_summaries(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = Path("/notes")
        fs.create_file(
            folder / "2026-01-03.md", contents="shipped the draft", encoding="utf-8"
        )
        fs.create_file(folder / "2026-01-04.md", contents="rested", encoding="utf-8")
        fs.create_file(
            folder / "2026-03-01.md", contents="started the garden", encoding="utf-8"
        )
        fs.create_file(folder / "2025-12-31.md", contents="last year", encoding="utf-8")
        fs.create_dir("/out")
        output = Path("/out/review.md")
        fake = _FakeSummarizer()
        reviewer = _FakeReviewer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(reviewer))

        code = main(
            ["2026", str(folder), "--model", "openai/gpt-4o-mini", "-o", str(output)]
        )

        assert code == 0
        text = output.read_text(encoding="utf-8")
        assert text == "# 2026 year review\n\nreview of 2026\n"
        assert "summary of January" not in text
        assert "shipped the draft" not in text
        assert [call["month"] for call in fake.calls] == ["January", "March"]
        assert "shipped the draft" in str(fake.calls[0]["notes"])
        assert "rested" in str(fake.calls[0]["notes"])
        assert "started the garden" in str(fake.calls[1]["notes"])
        assert "last year" not in str(fake.calls)
        assert reviewer.calls == [
            {
                "year": 2026,
                "summaries": json.dumps(
                    [
                        {"summary": "summary of January"},
                        {"summary": "summary of March"},
                    ],
                    indent=2,
                ),
            }
        ]
        assert "shipped the draft" not in str(reviewer.calls)
        captured = capsys.readouterr()
        assert "January    starting" in captured.err
        assert "January    generated" in captured.err
        assert "March      starting" in captured.err
        assert "March      generated" in captured.err
        assert "Review     waiting" in captured.err
        assert "Review     starting" in captured.err
        assert "Review     generated" in captured.err
        assert "Collected 3 daily notes for 2026" in captured.err
        assert f"Wrote {output}" in captured.err

    def test_stores_each_month_before_the_next_without_printing_it(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        fs.create_dir("/out")
        output = Path("/out/review.md")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        snapshots: list[list[str]] = []

        class Recording(_FakeSummarizer):
            def __call__(self, *, year: int, month: str, notes: str) -> str:
                snapshots.append([path.name for path in _stored_months()])
                return super().__call__(year=year, month=month, notes=notes)

        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(Recording())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(
            ["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)]
        )

        assert code == 0
        assert snapshots == [[], ["01.md"]]
        text = output.read_text(encoding="utf-8")
        assert text == "# 2026 year review\n\nreview of 2026\n"
        assert "summary of" not in text

    def test_creates_missing_output_parent_directories(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        output = Path("/out/nested/review.md")
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(
            ["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)]
        )

        assert code == 0
        assert output.is_file()

    def test_reads_each_month_only_when_ready_to_summarize(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from yearscope import notes as notes_module

        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        read_batches: list[list[str]] = []
        seen_at_summarize: list[list[list[str]]] = []
        original_read = notes_module.read_daily_notes

        def spy_read(folder: Path | str, names: list[str]) -> list[tuple[str, str]]:
            read_batches.append(list(names))
            return original_read(folder, names)

        class Recording(_FakeSummarizer):
            def __call__(self, *, year: int, month: str, notes: str) -> str:
                seen_at_summarize.append([list(batch) for batch in read_batches])
                return super().__call__(year=year, month=month, notes=notes)

        monkeypatch.setattr("yearscope.summarize.read_daily_notes", spy_read)
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(Recording())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 0
        assert seen_at_summarize == [
            [["2026-01-03.md"]],
            [["2026-01-03.md"], ["2026-02-01.md"]],
        ]

    def test_keeps_finished_months_when_interrupted(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")

        class StopAfterFirst:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, *, year: int, month: str, notes: str) -> str:
                self.calls += 1
                if self.calls > 1:
                    raise KeyboardInterrupt
                return f"summary of {month}"

        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(StopAfterFirst())
        )

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 130
        captured = capsys.readouterr()
        assert captured.out == ""
        stored = _stored_months(1)
        assert len(stored) == 1
        assert stored[0].read_text(encoding="utf-8") == "summary of January\n"
        assert _stored_months(2) == []
        assert "Collected" not in captured.err

    def test_reviews_only_after_every_month_is_written(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file(
            "/notes/2026-01-03.md", contents="shipped the draft", encoding="utf-8"
        )
        fs.create_file(
            "/notes/2026-03-01.md", contents="started the garden", encoding="utf-8"
        )
        fs.create_dir("/out")
        output = Path("/out/review.md")
        seen: list[str] = []

        class Recording:
            def __call__(self, *, year: int, summaries: str) -> str:
                seen.append(
                    output.read_text(encoding="utf-8") if output.exists() else ""
                )
                seen.append(summaries)
                return "the year in review"

        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(Recording())
        )

        code = main(
            ["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)]
        )

        assert code == 0
        assert seen[0] == ""
        assert json.loads(seen[1]) == [
            {"summary": "summary of January"},
            {"summary": "summary of March"},
        ]
        assert "shipped the draft" not in seen[1]
        assert "started the garden" not in seen[1]
        assert output.read_text(encoding="utf-8") == (
            "# 2026 year review\n\nthe year in review\n"
        )
        assert "summary of" not in output.read_text(encoding="utf-8")

    def test_keeps_monthly_summaries_when_the_year_review_is_interrupted(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")

        class StopReview:
            def __call__(self, *, year: int, summaries: str) -> str:
                raise KeyboardInterrupt

        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(StopReview())
        )

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 130
        captured = capsys.readouterr()
        assert captured.out == ""
        assert [path.name for path in _stored_months()] == ["01.md", "02.md"]
        assert "Review     starting" in captured.err
        assert "Collected" not in captured.err

    def test_keeps_written_summaries_when_the_year_review_fails(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")

        class Boom:
            def __call__(self, *, year: int, summaries: str) -> str:
                raise RuntimeError("network down")

        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(Boom()))

        with pytest.raises(RuntimeError, match="network down"):
            main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        captured = capsys.readouterr()
        assert captured.out == ""
        stored = _stored_months(1)
        assert stored[0].read_text(encoding="utf-8") == (
            _summary_text("January") + "\n"
        )

    def test_prints_the_year_review_without_monthly_summaries(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 0
        captured = capsys.readouterr()
        assert captured.out == "# 2026 year review\n\nreview of 2026\n"
        assert "summary of January" not in captured.out
        assert "hello" not in captured.out
        assert "Review     starting" in captured.err
        assert "January    generated" in captured.err
        assert "Collected 1 daily note for 2026" in captured.err

    def test_uses_model_from_the_environment(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        seen: list[str] = []
        monkeypatch.delenv("YEARSCOPE_MODEL", raising=False)
        monkeypatch.setenv("YEARSCOPE_MODEL", "openai/from-env")
        monkeypatch.setattr(
            "yearscope.cli.LanguageModel",
            lambda model, params=None, base_url=None, **kwargs: (
                seen.append(model) or object()
            ),
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(["2026", "/notes"])

        assert code == 0
        assert seen == ["openai/from-env"]

    def test_model_flag_overrides_environment(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        seen: list[str] = []
        monkeypatch.setenv("YEARSCOPE_MODEL", "openai/from-env")
        monkeypatch.setattr(
            "yearscope.cli.LanguageModel",
            lambda model, params=None, base_url=None, **kwargs: (
                seen.append(model) or object()
            ),
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(["2026", "/notes", "--model", "openai/from-flag"])

        assert code == 0
        assert seen == ["openai/from-flag"]

    def test_passes_session_params_to_language_model(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        seen: list[tuple[str, object]] = []
        monkeypatch.setenv("YEARSCOPE_MODEL_PARAMS", '{"temperature": 0.5}')
        monkeypatch.setattr(
            "yearscope.cli.LanguageModel",
            lambda model, params=None, base_url=None, **kwargs: (
                seen.append((model, params)) or object()
            ),
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(
            [
                "2026",
                "/notes",
                "--model",
                "ollama/qwen3:8b",
                "--param",
                "temperature=0.2",
                "--param",
                'extra_body={"think": false}',
            ]
        )

        assert code == 0
        assert seen == [
            (
                "ollama/qwen3:8b",
                {"temperature": 0.2, "extra_body": {"think": False}},
            )
        ]

    def test_passes_base_url_to_the_language_model(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        seen: list[tuple[str, str | None]] = []
        monkeypatch.delenv("YEARSCOPE_BASE_URL", raising=False)
        monkeypatch.setattr(
            "yearscope.cli.LanguageModel",
            lambda model, params=None, base_url=None, **kwargs: (
                seen.append((model, base_url)) or object()
            ),
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(
            [
                "2026",
                "/notes",
                "--model",
                "qwen3:8b",
                "--base-url",
                "http://127.0.0.1:11434/v1",
            ]
        )

        assert code == 0
        assert seen == [("qwen3:8b", "http://127.0.0.1:11434/v1")]

    def test_rejects_invalid_param_flag(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fs.create_dir("/notes")

        code = main(["2026", "/notes", "--param", "bad"])

        assert code == 2
        assert "expected KEY=VALUE" in capsys.readouterr().err

    def test_requires_a_model_when_notes_have_text(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        monkeypatch.delenv("YEARSCOPE_MODEL", raising=False)

        code = main(["2026", "/notes"])

        assert code == 2
        assert "YEARSCOPE_MODEL" in capsys.readouterr().err

    def test_does_nothing_when_notes_are_blank(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents=" \n", encoding="utf-8")
        output = Path("/out/review.md")
        monkeypatch.delenv("YEARSCOPE_MODEL", raising=False)

        def fail() -> None:
            raise AssertionError("model should not be built")

        monkeypatch.setattr("yearscope.cli.complete_month_summary", fail)
        monkeypatch.setattr("yearscope.cli.complete_year_review", fail)

        code = main(["2026", "/notes", "-o", str(output)])

        assert code == 0
        assert not output.exists()
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_does_nothing_when_there_are_no_notes(
        self, fs: FakeFilesystem, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fs.create_dir("/notes")

        code = main(["2026", "/notes"])

        assert code == 0
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_reads_a_suffix_after_the_date(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03_Sat.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-01-04.md", contents="official", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 0
        captured = capsys.readouterr()
        assert captured.out == "# 2026 year review\n\nreview of 2026\n"
        assert "summary of January" not in captured.out
        assert "Collected 2 daily notes for 2026" in captured.err

    def test_model_failure_propagates(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")

        class Boom:
            def __call__(self, *, year: int, month: str, notes: str) -> str:
                raise RuntimeError("network down")

        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(Boom()))

        with pytest.raises(RuntimeError, match="network down"):
            main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

    def test_rejects_non_utf8_notes(
        self, fs: FakeFilesystem, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents=b"\xff")

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 1
        assert "not valid UTF-8" in capsys.readouterr().err

    def test_missing_folder(
        self, fs: FakeFilesystem, capsys: pytest.CaptureFixture[str]
    ) -> None:
        folder = Path("/notes/missing")

        code = main(["2026", str(folder)])

        assert code == 2
        assert f"folder not found: {folder}" in capsys.readouterr().err

    def test_rejects_file_as_folder(
        self, fs: FakeFilesystem, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fs.create_file("/notes.md", contents="x", encoding="utf-8")

        code = main(["2026", "/notes.md"])

        assert code == 2
        assert "not a folder" in capsys.readouterr().err

    def test_rejects_year_out_of_range(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = main(["10000", "/notes"])

        assert code == 2
        assert "10000 is not in the range 1<=x<=9999" in capsys.readouterr().err

    def test_reuses_stored_monthly_summaries_for_identical_inputs(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-03-01.md", contents="garden", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        fake = _FakeSummarizer()
        reviewer = _FakeReviewer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(reviewer))

        assert (
            main(
                [
                    "2026",
                    "/notes",
                    "--model",
                    "openai/gpt-4o-mini",
                    "--param",
                    "temperature=0.1",
                ]
            )
            == 0
        )
        first = capsys.readouterr()

        assert (
            main(
                [
                    "2026",
                    "/notes",
                    "--model",
                    "openai/gpt-4o-mini",
                    "--param",
                    "temperature=0.9",
                ]
            )
            == 0
        )

        assert [call["month"] for call in fake.calls] == ["January", "March"]
        assert len(reviewer.calls) == 2
        assert reviewer.calls[1] == reviewer.calls[0]
        assert "January    starting" in first.err
        assert "March      starting" in first.err
        second = capsys.readouterr()
        assert "January    stored" in second.err
        assert "March      stored" in second.err
        assert "January    starting" not in second.err
        assert "March      starting" not in second.err
        assert "Review     starting" in second.err
        assert "summary of January" not in first.out
        assert "summary of January" not in second.out
        assert second.out == first.out

    def test_reuses_stored_months_when_notes_change(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        fake = _FakeSummarizer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0
        capsys.readouterr()
        Path("/notes/2026-02-01.md").write_text("changed", encoding="utf-8")
        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0

        assert [call["month"] for call in fake.calls] == ["January", "February"]
        second = capsys.readouterr()
        assert "January    stored" in second.err
        assert "February   stored" in second.err
        assert "February   starting" not in second.err
        assert len(list(Path("/yearscope").rglob("meta.json"))) == 1

    def test_reuses_months_from_a_folder_named_with_a_note_checksum(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        _clear_locale(monkeypatch)
        prefix = summary_run_id(
            "openai/gpt-4o-mini",
            year=2026,
            language="English",
            month_prompt=render_system_prompt(MONTH_SUMMARY_SYSTEM_PROMPT, "English"),
            year_prompt=render_system_prompt(YEAR_REVIEW_SYSTEM_PROMPT, "English"),
        ).rsplit("__", 1)[0]
        legacy = Path("/yearscope") / f"{prefix}__0123456789ab"
        fs.create_file(
            legacy / "01.md",
            contents=_summary_text("January") + "\n",
            encoding="utf-8",
        )
        fs.create_file(
            legacy / "meta.json",
            contents=json.dumps({"model": "openai/gpt-4o-mini", "language": "English"}),
            encoding="utf-8",
        )
        fake = _FakeSummarizer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert (
            main(
                [
                    "2026",
                    "/notes",
                    "--model",
                    "openai/gpt-4o-mini",
                    "--language",
                    "English",
                ]
            )
            == 0
        )

        assert [call["month"] for call in fake.calls] == ["February"]
        assert "January    stored" in capsys.readouterr().err
        assert not (legacy / "01.md").exists()
        stored = _stored_months(1)
        assert len(stored) == 1
        assert stored[0].read_text(encoding="utf-8") == _summary_text("January") + "\n"

    def test_uses_a_different_run_when_the_model_changes(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        fake = _FakeSummarizer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0
        assert main(["2026", "/notes", "--model", "openai/gpt-4o"]) == 0

        assert [call["month"] for call in fake.calls] == [
            "January",
            "February",
            "January",
            "February",
        ]
        assert len(list(Path("/yearscope").rglob("meta.json"))) == 2

    def test_writes_a_stored_month_before_summarizing_the_next(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        fs.create_dir("/out")
        output = Path("/out/review.md")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        snapshots: list[str] = []

        class Recording(_FakeSummarizer):
            def __call__(self, *, year: int, month: str, notes: str) -> str:
                stored = _stored_months(1)
                snapshots.append(
                    stored[0].read_text(encoding="utf-8") if stored else ""
                )
                return super().__call__(year=year, month=month, notes=notes)

        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(Recording())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert (
            main(["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)])
            == 0
        )

        assert snapshots == ["", _summary_text("January") + "\n"]
        assert "summary of" not in output.read_text(encoding="utf-8")

    def test_fresh_discards_only_the_matching_run(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        fs.create_file(
            "/yearscope/unrelated/keep.md", contents="keep", encoding="utf-8"
        )
        fake = _FakeSummarizer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0
        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini", "--fresh"]) == 0

        assert [call["month"] for call in fake.calls] == ["January", "January"]
        assert Path("/yearscope/unrelated/keep.md").is_file()
        assert "Starting fresh monthly summaries" in capsys.readouterr().err
        assert len(list(Path("/yearscope").rglob("meta.json"))) == 1

    def test_names_the_run_directory_and_writes_a_label(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert (
            main(
                [
                    "2026",
                    "/notes",
                    "--model",
                    "ollama/qwen4:35b-a3b",
                    "--language",
                    "zh-CN",
                ]
            )
            == 0
        )

        runs = list(Path("/yearscope").iterdir())
        assert len(runs) == 1
        label = json.loads((runs[0] / "meta.json").read_text(encoding="utf-8"))
        assert runs[0].name.startswith("2026__ollama-qwen4-35b-a3b__zh-CN__")
        assert runs[0].name.endswith(label["digest"][:12])
        assert label["model"] == "ollama/qwen4:35b-a3b"
        assert label["language"] == "zh-CN"
        assert label["folder"] == "/notes"
        assert label["notes"] == 2

    def test_passes_the_requested_language_and_stores_it_separately(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        _clear_locale(monkeypatch)
        systems: list[str] = []

        def complete_month(
            lm: object, *, year: int, month: str, notes: str, system: str
        ) -> str:
            systems.append(system)
            return _summary_text(month)

        def complete_year(lm: object, *, year: int, summaries: str, system: str) -> str:
            systems.append(system)
            return f"review of {year}"

        monkeypatch.setattr("yearscope.cli.complete_month_summary", complete_month)
        monkeypatch.setattr("yearscope.cli.complete_year_review", complete_year)

        assert main(["2026", "/notes", "--model", "m"]) == 0
        default_runs = {path.name for path in Path("/yearscope").iterdir()}
        assert next(iter(default_runs)).startswith("2026__m__English__")
        assert len(default_runs) == 1
        assert len(systems) == 2
        assert "The required output language is: English." in systems[0]
        assert "The required output language is: English." in systems[1]
        assert "{OUTPUT_LANGUAGE}" not in systems[0]
        assert "{OUTPUT_LANGUAGE}" not in systems[1]

        systems.clear()
        assert main(["2026", "/notes", "--model", "m", "--language", "ja"]) == 0
        ja_runs = {path.name for path in Path("/yearscope").iterdir()} - default_runs
        assert len(ja_runs) == 1
        assert next(iter(ja_runs)).startswith("2026__m__ja__")
        assert "The required output language is: ja." in systems[0]
        assert "The required output language is: ja." in systems[1]

    def test_infers_the_output_language_from_the_locale(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        monkeypatch.setattr(
            "yearscope.cli.default_data_dir", lambda: Path("/yearscope")
        )
        _clear_locale(monkeypatch)
        monkeypatch.setenv("LANG", "zh_CN.UTF-8")
        systems: list[str] = []

        def complete_month(
            lm: object, *, year: int, month: str, notes: str, system: str
        ) -> str:
            systems.append(system)
            return json.dumps({"summary": "summary"})

        def complete_year(lm: object, *, year: int, summaries: str, system: str) -> str:
            systems.append(system)
            return "review"

        monkeypatch.setattr("yearscope.cli.complete_month_summary", complete_month)
        monkeypatch.setattr("yearscope.cli.complete_year_review", complete_year)

        assert main(["2026", "/notes", "--model", "m"]) == 0
        locale_runs = {path.name for path in Path("/yearscope").iterdir()}
        assert "The required output language is: zh-CN." in systems[0]
        assert "The required output language is: zh-CN." in systems[1]

        systems.clear()
        _clear_locale(monkeypatch)
        assert main(["2026", "/notes", "--model", "m"]) == 0
        english_runs = {
            path.name for path in Path("/yearscope").iterdir()
        } - locale_runs
        assert len(english_runs) == 1
        assert "The required output language is: English." in systems[0]

    def test_rejects_an_empty_language(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")

        code = main(["2026", "/notes", "--model", "m", "--language", "   "])

        assert code == 2
        assert "empty" in capsys.readouterr().err


class TestResolveRequestParams:
    def test_parses_cli_json_and_string_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("YEARSCOPE_MODEL_PARAMS", raising=False)
        params = resolve_request_params(
            [
                "reasoning_effort=none",
                "temperature=0.2",
                'extra_body={"think": false}',
            ]
        )
        assert params == {
            "reasoning_effort": "none",
            "temperature": 0.2,
            "extra_body": {"think": False},
        }

    def test_overrides_env_json_with_cli_params(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "YEARSCOPE_MODEL_PARAMS",
            '{"temperature": 0.7, "max_tokens": 500}',
        )
        params = resolve_request_params(["temperature=0.1"])
        assert params == {"temperature": 0.1, "max_tokens": 500}

    def test_rejects_invalid_env_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("YEARSCOPE_MODEL_PARAMS", "{bad")
        with pytest.raises(ValueError, match="YEARSCOPE_MODEL_PARAMS"):
            resolve_request_params([])

    def test_rejects_non_object_env_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("YEARSCOPE_MODEL_PARAMS", "[1, 2]")
        with pytest.raises(ValueError, match="must be a JSON object"):
            resolve_request_params([])

    def test_rejects_invalid_param_syntax(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("YEARSCOPE_MODEL_PARAMS", raising=False)
        with pytest.raises(ValueError, match="expected KEY=VALUE"):
            resolve_request_params(["no-equals"])


class TestResolveBaseUrl:
    def test_prefers_the_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("YEARSCOPE_BASE_URL", "http://from-env/v1")
        assert resolve_base_url("http://from-flag/v1") == "http://from-flag/v1"

    def test_reads_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("YEARSCOPE_BASE_URL", " http://from-env/v1 ")
        assert resolve_base_url(None) == "http://from-env/v1"

    def test_returns_none_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("YEARSCOPE_BASE_URL", raising=False)
        assert resolve_base_url(None) is None
        assert resolve_base_url("  ") is None


class TestResolveOutputLanguage:
    def test_prefers_the_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LC_ALL", "zh_CN.UTF-8")
        assert resolve_output_language(" Japanese ") == "Japanese"

    def test_rejects_an_empty_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LANG", "fr_FR.UTF-8")
        with pytest.raises(ValueError, match="empty"):
            resolve_output_language("  ")

    def test_reads_a_regional_locale(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _clear_locale(monkeypatch)
        monkeypatch.setenv("LANG", "zh_CN.UTF-8")
        assert resolve_output_language(None) == "zh-CN"

    def test_prefers_lc_all_over_the_other_locale_variables(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LC_ALL", "pt_BR.UTF-8")
        monkeypatch.setenv("LC_MESSAGES", "ja_JP.UTF-8")
        monkeypatch.setenv("LANG", "en_GB.UTF-8")
        assert resolve_output_language(None) == "pt-BR"

    def test_prefers_lc_messages_over_lang(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LC_ALL", raising=False)
        monkeypatch.setenv("LC_MESSAGES", "en_GB.UTF-8")
        monkeypatch.setenv("LANG", "zh_CN.UTF-8")
        assert resolve_output_language(None) == "en-GB"

    def test_skips_c_posix_and_blank_locales(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for value in ("C", "POSIX", "C.UTF-8", "", "  "):
            _clear_locale(monkeypatch)
            monkeypatch.setenv("LC_ALL", value)
            monkeypatch.setenv("LANG", "ja_JP.UTF-8")
            assert resolve_output_language(None) == "ja-JP"

    def test_strips_encoding_and_modifiers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_locale(monkeypatch)
        monkeypatch.setenv("LANG", "en_US.UTF-8@euro")
        assert resolve_output_language(None) == "en-US"
        monkeypatch.setenv("LANG", "en_US@euro")
        assert resolve_output_language(None) == "en-US"

    def test_falls_back_to_english(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _clear_locale(monkeypatch)
        assert resolve_output_language(None) == "English"
        monkeypatch.setenv("LANG", "C")
        assert resolve_output_language(None) == "English"
