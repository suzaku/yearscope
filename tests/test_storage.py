from pathlib import Path

import pytest
from pyfakefs.fake_filesystem import FakeFilesystem

from yearscope.storage import (
    MonthlySummaryStore,
    clear_run_store,
    default_data_dir,
    summary_run_id,
)


def _summary_run_id(
    names: list[str],
    model: str,
    *,
    month_prompt: str = "month prompt",
    year_prompt: str = "year prompt",
) -> str:
    return summary_run_id(
        Path("/notes"),
        names,
        model,
        month_prompt=month_prompt,
        year_prompt=year_prompt,
    )


class TestDefaultDataDir:
    def test_uses_a_hidden_folder_in_the_home_directory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("yearscope.storage.sys.platform", "darwin")
        monkeypatch.setattr("yearscope.storage.Path.home", lambda: Path("/home/satoru"))

        assert default_data_dir() == Path("/home/satoru/.yearscope")

    def test_uses_local_app_data_on_windows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("yearscope.storage.sys.platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", "C:/Users/satoru/AppData/Local")

        assert default_data_dir() == Path("C:/Users/satoru/AppData/Local/yearscope")

    def test_falls_back_to_the_windows_local_app_data_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("yearscope.storage.sys.platform", "win32")
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        monkeypatch.setattr(
            "yearscope.storage.Path.home", lambda: Path("C:/Users/satoru")
        )

        assert default_data_dir() == Path("C:/Users/satoru/AppData/Local/yearscope")


class TestSummaryRunId:
    def test_changes_when_note_contents_change(self, fs: FakeFilesystem) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="first", encoding="utf-8")
        first = _summary_run_id(["2026-01-03.md"], "model-a")
        Path("/notes/2026-01-03.md").write_text("changed", encoding="utf-8")

        assert _summary_run_id(["2026-01-03.md"], "model-a") != first

    def test_changes_when_model_changes(self, fs: FakeFilesystem) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="same", encoding="utf-8")

        assert _summary_run_id(["2026-01-03.md"], "model-a") != _summary_run_id(
            ["2026-01-03.md"], "model-b"
        )

    def test_changes_when_either_prompt_changes(self, fs: FakeFilesystem) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="same", encoding="utf-8")
        original = _summary_run_id(["2026-01-03.md"], "model")
        changed_month = _summary_run_id(
            ["2026-01-03.md"], "model", month_prompt="changed"
        )
        changed_year = _summary_run_id(
            ["2026-01-03.md"],
            "model",
            month_prompt="changed",
            year_prompt="changed",
        )

        assert changed_month != original
        assert changed_year != changed_month

    def test_is_independent_of_note_order(self, fs: FakeFilesystem) -> None:
        fs.create_file("/notes/2026-01-03.md", contents="one", encoding="utf-8")
        fs.create_file("/notes/2026-02-03.md", contents="two", encoding="utf-8")

        assert _summary_run_id(
            ["2026-01-03.md", "2026-02-03.md"], "model"
        ) == _summary_run_id(["2026-02-03.md", "2026-01-03.md"], "model")


class TestMonthlySummaryStore:
    def test_reads_and_writes_summaries(self, fs: FakeFilesystem) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))
        store.put(2026, 1, "  Shipped the draft.\n")

        assert store.get(2026, 1) == "Shipped the draft."
        assert Path("/yearscope/run-id/2026/01.md").read_text(encoding="utf-8") == (
            "Shipped the draft.\n"
        )
        assert not Path("/yearscope/run-id/2026/01.md.tmp").exists()

    def test_returns_none_for_a_missing_summary(self, fs: FakeFilesystem) -> None:
        assert MonthlySummaryStore(Path("/yearscope/run-id")).get(2026, 1) is None

    def test_reports_an_empty_existing_summary(self, fs: FakeFilesystem) -> None:
        fs.create_file("/yearscope/run-id/2026/01.md", contents=" \n", encoding="utf-8")

        with pytest.raises(ValueError, match="stored monthly summary is empty"):
            MonthlySummaryStore(Path("/yearscope/run-id")).get(2026, 1)

    def test_rejects_an_empty_summary(self, fs: FakeFilesystem) -> None:
        with pytest.raises(ValueError, match="empty summary"):
            MonthlySummaryStore(Path("/yearscope/run-id")).put(2026, 1, "  ")

        assert not Path("/yearscope/run-id").exists()

    def test_publishes_a_stream_only_when_it_finishes(self, fs: FakeFilesystem) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))
        target = Path("/yearscope/run-id/2026/01.md")
        temporary = Path("/yearscope/run-id/2026/01.md.tmp")

        with store.writing(2026, 1) as draft:
            draft.write("Ship")
            assert store.get(2026, 1) is None
            assert not target.exists()
            assert temporary.exists()
            draft.write("ped the draft.")

        assert store.get(2026, 1) == "Shipped the draft."
        assert target.read_text(encoding="utf-8") == "Shipped the draft.\n"
        assert not temporary.exists()

    def test_leaves_a_stored_summary_unchanged_when_interrupted(
        self, fs: FakeFilesystem
    ) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))
        store.put(2026, 1, "complete")

        with pytest.raises(KeyboardInterrupt), store.writing(2026, 1) as draft:
            draft.write("partial")
            raise KeyboardInterrupt

        assert store.get(2026, 1) == "complete"
        assert not Path("/yearscope/run-id/2026/01.md.tmp").exists()

    def test_discards_a_failed_attempt_before_retrying(
        self, fs: FakeFilesystem
    ) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))

        with store.writing(2026, 1) as draft:
            draft.write("partial")
            draft.reset()
            draft.write("final")

        assert store.get(2026, 1) == "final"
        assert not Path("/yearscope/run-id/2026/01.md.tmp").exists()

    def test_does_not_publish_an_empty_stream(self, fs: FakeFilesystem) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))

        with (
            pytest.raises(ValueError, match="empty summary"),
            store.writing(2026, 1) as draft,
        ):
            draft.write("  \n")

        assert store.get(2026, 1) is None
        assert not Path("/yearscope/run-id/2026/01.md.tmp").exists()


class TestClearRunStore:
    def test_removes_only_the_selected_run(self, fs: FakeFilesystem) -> None:
        fs.create_file("/yearscope/run-a/2026/01.md", contents="a", encoding="utf-8")
        fs.create_file("/yearscope/run-b/2026/01.md", contents="b", encoding="utf-8")

        clear_run_store(Path("/yearscope/run-a"))

        assert not Path("/yearscope/run-a").exists()
        assert Path("/yearscope/run-b/2026/01.md").exists()

    def test_ignores_a_missing_directory(self, fs: FakeFilesystem) -> None:
        clear_run_store(Path("/yearscope/missing"))

        assert not Path("/yearscope/missing").exists()

    def test_removes_a_file_at_the_run_path(self, fs: FakeFilesystem) -> None:
        fs.create_file("/yearscope/run", contents="nope", encoding="utf-8")

        clear_run_store(Path("/yearscope/run"))

        assert not Path("/yearscope/run").exists()
