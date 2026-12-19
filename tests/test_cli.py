from pathlib import Path

import pytest
from pyfakefs.fake_filesystem import FakeFilesystem

from yearscope.cli import main, resolve_base_url, resolve_request_params


class _FakeSummarizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, *, year: int, month: str, notes: str) -> str:
        self.calls.append({"year": year, "month": month, "notes": notes})
        return f"summary of {month}"


class _FakeReviewer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, *, year: int, summaries: str) -> str:
        self.calls.append({"year": year, "summaries": summaries})
        return f"review of {year}"


def _model_call(call):
    """Adapt a prompt callable to the (lm, **kwargs) functions the CLI calls."""

    def complete(lm: object, **kwargs: object) -> str:
        return call(**kwargs)

    return complete


class TestMain:
    def test_writes_month_summaries(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = Path("/notes")
        fs.create_file(folder / "2026-01-03.md", contents="shipped the draft", encoding="utf-8")
        fs.create_file(folder / "2026-01-04.md", contents="rested", encoding="utf-8")
        fs.create_file(folder / "2026-03-01.md", contents="started the garden", encoding="utf-8")
        fs.create_file(folder / "2025-12-31.md", contents="last year", encoding="utf-8")
        fs.create_dir("/out")
        output = Path("/out/review.md")
        fake = _FakeSummarizer()
        reviewer = _FakeReviewer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(reviewer))

        code = main(["2026", str(folder), "--model", "openai/gpt-4o-mini", "-o", str(output)])

        assert code == 0
        text = output.read_text(encoding="utf-8")
        assert text == (
            "# 2026 monthly summaries\n"
            "\n"
            "## January\n"
            "summary of January\n"
            "\n"
            "## March\n"
            "summary of March\n"
            "\n"
            "# 2026 year review\n"
            "\n"
            "review of 2026\n"
        )
        assert "shipped the draft" not in text
        assert [call["month"] for call in fake.calls] == ["January", "March"]
        assert "shipped the draft" in str(fake.calls[0]["notes"])
        assert "rested" in str(fake.calls[0]["notes"])
        assert "started the garden" in str(fake.calls[1]["notes"])
        assert "last year" not in str(fake.calls)
        assert reviewer.calls == [
            {
                "year": 2026,
                "summaries": (
                    "## January\n"
                    "summary of January\n"
                    "\n"
                    "## March\n"
                    "summary of March"
                ),
            }
        ]
        assert "shipped the draft" not in str(reviewer.calls)
        captured = capsys.readouterr()
        assert "Summarizing January (2 notes)..." in captured.err
        assert "Summarizing March (1 note)..." in captured.err
        assert "Reviewing 2026 (2 monthly summaries)..." in captured.err
        assert "Collected 3 daily notes for 2026" in captured.err
        assert f"Wrote {output}" in captured.err

    def test_writes_each_month_to_the_output_file_before_the_next(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        fs.create_dir("/out")
        output = Path("/out/review.md")
        snapshots: list[str] = []

        class Recording(_FakeSummarizer):
            def __call__(self, *, year: int, month: str, notes: str) -> str:
                snapshots.append(output.read_text(encoding="utf-8") if output.exists() else "")
                return super().__call__(year=year, month=month, notes=notes)

        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(Recording()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(_FakeReviewer()))

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)])

        assert code == 0
        assert snapshots[0] == ""
        assert snapshots[1] == (
            "# 2026 monthly summaries\n"
            "\n"
            "## January\n"
            "summary of January\n"
        )
        assert "year review" not in snapshots[1]
        text = output.read_text(encoding="utf-8")
        assert "## February\nsummary of February\n" in text
        assert "# 2026 year review\n" in text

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

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)])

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
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(Recording()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(_FakeReviewer()))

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

        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(StopAfterFirst()))

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 130
        captured = capsys.readouterr()
        assert captured.out == (
            "# 2026 monthly summaries\n"
            "\n"
            "## January\n"
            "summary of January\n"
        )
        assert "February" not in captured.out
        assert "year review" not in captured.out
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
                seen.append(output.read_text(encoding="utf-8"))
                seen.append(summaries)
                return "the year in review"

        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(Recording()))

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)])

        assert code == 0
        assert seen[0] == (
            "# 2026 monthly summaries\n"
            "\n"
            "## January\n"
            "summary of January\n"
            "\n"
            "## March\n"
            "summary of March\n"
        )
        assert seen[1] == (
            "## January\n"
            "summary of January\n"
            "\n"
            "## March\n"
            "summary of March"
        )
        assert "shipped the draft" not in seen[1]
        assert "started the garden" not in seen[1]
        assert output.read_text(encoding="utf-8") == (
            seen[0] + "\n# 2026 year review\n\nthe year in review\n"
        )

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

        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(StopReview()))

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 130
        captured = capsys.readouterr()
        assert captured.out == (
            "# 2026 monthly summaries\n"
            "\n"
            "## January\n"
            "summary of January\n"
            "\n"
            "## February\n"
            "summary of February\n"
        )
        assert "year review" not in captured.out
        assert "Reviewing 2026 (2 monthly summaries)..." in captured.err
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

        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(Boom()))

        with pytest.raises(RuntimeError, match="network down"):
            main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        captured = capsys.readouterr()
        assert "## January\nsummary of January\n" in captured.out
        assert "year review" not in captured.out

    def test_prints_summaries_to_stdout(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(_FakeReviewer()))

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 0
        captured = capsys.readouterr()
        assert "## January\nsummary of January\n" in captured.out
        assert "# 2026 year review\n\nreview of 2026\n" in captured.out
        assert "hello" not in captured.out
        assert "Reviewing 2026 (1 monthly summary)..." in captured.err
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
            lambda model, params=None, base_url=None: seen.append(model) or object(),
        )
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(_FakeReviewer()))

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
            lambda model, params=None, base_url=None: seen.append(model) or object(),
        )
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(_FakeReviewer()))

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
            lambda model, params=None, base_url=None: seen.append((model, params)) or object(),
        )
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(_FakeReviewer()))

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
            lambda model, params=None, base_url=None: seen.append((model, base_url))
            or object(),
        )
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(_FakeReviewer()))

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
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer()))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(_FakeReviewer()))

        code = main(["2026", "/notes", "--model", "openai/gpt-4o-mini"])

        assert code == 0
        captured = capsys.readouterr()
        assert "## January\nsummary of January\n" in captured.out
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

    def test_missing_folder(self, fs: FakeFilesystem, capsys: pytest.CaptureFixture[str]) -> None:
        code = main(["2026", "/notes/missing"])

        assert code == 2
        assert "folder not found: /notes/missing" in capsys.readouterr().err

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

    def test_reuses_cached_monthly_summaries(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-03-01.md", contents="garden", encoding="utf-8")
        monkeypatch.setattr("yearscope.cli.default_cache_dir", lambda: Path("/cache"))
        fake = _FakeSummarizer()
        reviewer = _FakeReviewer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr("yearscope.cli.complete_year_review", _model_call(reviewer))

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0
        first = capsys.readouterr()

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0

        assert [call["month"] for call in fake.calls] == ["January", "March"]
        assert len(reviewer.calls) == 2
        assert reviewer.calls[1] == reviewer.calls[0]
        assert "Summarizing January (1 note)..." in first.err
        assert "Summarizing March (1 note)..." in first.err
        second = capsys.readouterr()
        assert "Using cached summary for January (1 note)..." in second.err
        assert "Using cached summary for March (1 note)..." in second.err
        assert "Summarizing" not in second.err
        assert "Reviewing 2026 (2 monthly summaries)..." in second.err
        assert second.out == first.out

    def test_reuses_a_cached_month_when_its_notes_change(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        monkeypatch.setattr("yearscope.cli.default_cache_dir", lambda: Path("/cache"))
        fake = _FakeSummarizer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0
        Path("/notes/2026-02-01.md").write_text("changed", encoding="utf-8")
        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0

        assert [call["month"] for call in fake.calls] == ["January", "February"]
        assert "changed" not in str(fake.calls)

    def test_writes_a_cached_month_before_summarizing_the_next(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_dir("/out")
        output = Path("/out/review.md")
        monkeypatch.setattr("yearscope.cli.default_cache_dir", lambda: Path("/cache"))
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )
        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)]) == 0

        fs.create_file("/notes/2026-02-01.md", contents="more", encoding="utf-8")
        snapshots: list[str] = []

        class Recording(_FakeSummarizer):
            def __call__(self, *, year: int, month: str, notes: str) -> str:
                snapshots.append(output.read_text(encoding="utf-8"))
                return super().__call__(year=year, month=month, notes=notes)

        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(Recording()))

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini", "-o", str(output)]) == 0

        assert snapshots == [
            (
                "# 2026 monthly summaries\n"
                "\n"
                "## January\n"
                "summary of January\n"
            )
        ]

    def test_versions_the_cache_by_the_month_summary_prompt_checksum(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        monkeypatch.setattr("yearscope.cli.default_cache_dir", lambda: Path("/cache"))
        monkeypatch.setattr(
            "yearscope.cli.month_summary_prompt_checksum", lambda: "month-prompt"
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_month_summary", _model_call(_FakeSummarizer())
        )
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0

        path = Path("/cache/month-prompt/2026/01.md")
        assert path.is_file()
        assert not Path("/cache/year-review").exists()
        payload = path.read_text(encoding="utf-8")
        assert "summary of January" in payload

    def test_reruns_monthly_summaries_when_the_prompt_checksum_changes(
        self,
        fs: FakeFilesystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        monkeypatch.setattr("yearscope.cli.default_cache_dir", lambda: Path("/cache"))
        versions = iter(["v1", "v2"])
        monkeypatch.setattr(
            "yearscope.cli.month_summary_prompt_checksum",
            lambda: next(versions),
        )
        fake = _FakeSummarizer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0
        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0

        assert [call["month"] for call in fake.calls] == ["January", "January"]
        assert Path("/cache/v1/2026/01.md").is_file()
        assert Path("/cache/v2/2026/01.md").is_file()

    def test_clear_cache_discards_monthly_summaries_before_running(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="hello", encoding="utf-8")
        fs.create_file("/cache/month-prompt/leftover.txt", contents="stale", encoding="utf-8")
        monkeypatch.setattr("yearscope.cli.default_cache_dir", lambda: Path("/cache"))
        monkeypatch.setattr(
            "yearscope.cli.month_summary_prompt_checksum", lambda: "month-prompt"
        )
        fake = _FakeSummarizer()
        monkeypatch.setattr("yearscope.cli.complete_month_summary", _model_call(fake))
        monkeypatch.setattr(
            "yearscope.cli.complete_year_review", _model_call(_FakeReviewer())
        )

        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini"]) == 0
        assert main(["2026", "/notes", "--model", "openai/gpt-4o-mini", "--clear-cache"]) == 0

        assert [call["month"] for call in fake.calls] == ["January", "January"]
        assert not Path("/cache/month-prompt/leftover.txt").exists()
        assert Path("/cache/month-prompt/2026/01.md").is_file()
        assert "Cleared monthly summary cache (/cache)" in capsys.readouterr().err

    def test_clears_the_cache_when_there_are_no_notes(
        self,
        fs: FakeFilesystem,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs.create_dir("/notes")
        fs.create_file("/cache/old/2026/01.json", contents="{}", encoding="utf-8")
        monkeypatch.setattr("yearscope.cli.default_cache_dir", lambda: Path("/cache"))

        code = main(["2026", "/notes", "--clear-cache"])

        assert code == 0
        assert not Path("/cache").exists()
        assert "Cleared monthly summary cache (/cache)" in capsys.readouterr().err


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

    def test_rejects_invalid_param_syntax(self, monkeypatch: pytest.MonkeyPatch) -> None:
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
