import json
import re
from pathlib import Path

import pytest
from pyfakefs.fake_filesystem import FakeFilesystem

from yearscope.storage import (
    MonthlySummaryStore,
    adopt_legacy_summaries,
    clear_run_store,
    default_data_dir,
    discard_configuration,
    locate_run_store,
    summary_run_id,
    write_run_label,
)


def _summary_run_id(
    model: str,
    *,
    year: int = 2026,
    language: str = "English",
    month_prompt: str = "month prompt",
    year_prompt: str = "year prompt",
) -> str:
    return summary_run_id(
        model,
        year=year,
        language=language,
        month_prompt=month_prompt,
        year_prompt=year_prompt,
    )


def _locate_run_store(
    model: str = "model-a",
    *,
    year: int = 2026,
    language: str = "English",
    month_prompt: str = "month prompt",
    year_prompt: str = "year prompt",
) -> tuple[Path, str]:
    return locate_run_store(
        Path("/yearscope"),
        model,
        year=year,
        language=language,
        month_prompt=month_prompt,
        year_prompt=year_prompt,
    )


def _legacy_label(path: Path, model: str, language: str = "English") -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "meta.json").write_text(
        json.dumps({"model": model, "language": language}),
        encoding="utf-8",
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
    def test_changes_when_model_changes(self) -> None:
        assert _summary_run_id("model-a") != _summary_run_id("model-b")

    def test_changes_when_either_prompt_changes(self) -> None:
        original = _summary_run_id("model")
        changed_month = _summary_run_id("model", month_prompt="changed")
        changed_year = _summary_run_id(
            "model",
            month_prompt="changed",
            year_prompt="changed",
        )

        assert changed_month != original
        assert changed_year != changed_month

    def test_includes_the_year_model_language_and_a_short_digest(self) -> None:
        year, model, language, suffix = _summary_run_id(
            "ollama/qwen4:35b-a3b",
            language="zh-CN",
        ).split("__")

        assert year == "2026"
        assert model == "ollama-qwen4-35b-a3b"
        assert language == "zh-CN"
        assert re.fullmatch(r"[0-9a-f]{12}", suffix)

    def test_changes_when_the_year_changes(self) -> None:
        assert _summary_run_id("model", year=2026) != _summary_run_id(
            "model", year=2025
        )

    def test_keeps_letters_from_other_scripts(self) -> None:
        assert _summary_run_id("model", language="日本語").split("__")[2] == "日本語"

    def test_uses_no_model_when_the_model_is_empty(self) -> None:
        assert _summary_run_id("").split("__")[1] == "no-model"

    def test_uses_no_language_when_the_language_slug_is_empty(self) -> None:
        assert _summary_run_id("model", language="///").split("__")[2] == "no-language"

    def test_caps_the_model_slug_without_dropping_it_from_the_digest(self) -> None:
        longer = _summary_run_id("m" * 48 + "a")
        other = _summary_run_id("m" * 48 + "b")

        assert longer.split("__")[1] == "m" * 48
        assert longer.split("__")[1] == other.split("__")[1]
        assert longer.rsplit("__", 1)[1] != other.rsplit("__", 1)[1]


class TestLocateRunStore:
    def test_uses_the_short_name_when_unlabeled(self, fs: FakeFilesystem) -> None:
        path, digest = _locate_run_store()

        assert path == Path("/yearscope") / _summary_run_id("model-a")
        assert path.name.endswith(digest[:12])
        assert not path.exists()

    def test_reuses_a_directory_labeled_with_the_same_digest(
        self, fs: FakeFilesystem
    ) -> None:
        path, digest = _locate_run_store()
        write_run_label(
            path,
            model="model-a",
            language="English",
            folder=Path("/notes"),
            notes=1,
            digest=digest,
        )

        again, again_digest = _locate_run_store()

        assert again == path
        assert again_digest == digest

    def test_uses_the_full_digest_when_the_label_differs(
        self, fs: FakeFilesystem
    ) -> None:
        path, digest = _locate_run_store()
        write_run_label(
            path,
            model="other",
            language="English",
            folder=Path("/elsewhere"),
            notes=1,
            digest="0" * 64,
        )

        other, other_digest = _locate_run_store()

        assert other != path
        assert other.name == f"{path.name.rsplit('__', 1)[0]}__{digest}"
        assert other_digest == digest
        assert (path / "meta.json").is_file()

    def test_rejects_a_label_that_is_not_json(self, fs: FakeFilesystem) -> None:
        path, _digest = _locate_run_store()
        fs.create_file(path / "meta.json", contents="{", encoding="utf-8")

        with pytest.raises(ValueError, match="not valid JSON"):
            _locate_run_store()

    def test_rejects_a_label_without_a_digest(self, fs: FakeFilesystem) -> None:
        path, _digest = _locate_run_store()
        fs.create_file(path / "meta.json", contents="{}", encoding="utf-8")

        with pytest.raises(ValueError, match="missing a digest"):
            _locate_run_store()

    def test_rejects_a_full_digest_directory_labeled_for_something_else(
        self, fs: FakeFilesystem
    ) -> None:
        path, digest = _locate_run_store()
        write_run_label(
            path,
            model="other",
            language="English",
            folder=Path("/elsewhere"),
            notes=1,
            digest="0" * 64,
        )
        full = path.with_name(f"{path.name.rsplit('__', 1)[0]}__{digest}")
        write_run_label(
            full,
            model="other",
            language="English",
            folder=Path("/elsewhere"),
            notes=1,
            digest="1" * 64,
        )

        with pytest.raises(ValueError, match="does not match its directory"):
            _locate_run_store()


class TestWriteRunLabel:
    def test_writes_the_label(self, fs: FakeFilesystem) -> None:
        path = Path("/yearscope/run")
        digest = "a" * 64

        write_run_label(
            path,
            model="ollama/qwen4:35b-a3b",
            language="日本語",
            folder=Path("/notes"),
            notes=3,
            digest=digest,
        )

        text = (path / "meta.json").read_text(encoding="utf-8")
        loaded = json.loads(text)
        assert loaded == {
            "model": "ollama/qwen4:35b-a3b",
            "language": "日本語",
            "folder": "/notes",
            "notes": 3,
            "digest": digest,
            "updated": loaded["updated"],
        }
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", loaded["updated"])
        assert "日本語" in text
        assert text.endswith("\n")
        assert not (path / "meta.json.tmp").exists()

    def test_replaces_the_label_without_touching_summaries(
        self, fs: FakeFilesystem
    ) -> None:
        path = Path("/yearscope/run")
        fs.create_file(path / "01.md", contents="kept\n", encoding="utf-8")
        write_run_label(
            path,
            model="model",
            language="English",
            folder=Path("/notes"),
            notes=1,
            digest="a" * 64,
        )

        write_run_label(
            path,
            model="model",
            language="English",
            folder=Path("/other"),
            notes=2,
            digest="a" * 64,
        )

        loaded = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        assert loaded["folder"] == "/other"
        assert loaded["notes"] == 2
        assert (path / "01.md").read_text(encoding="utf-8") == "kept\n"


class TestMonthlySummaryStore:
    def test_reads_and_writes_summaries(self, fs: FakeFilesystem) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))
        store.put(1, "  Shipped the draft.\n")

        assert store.get(1) == "Shipped the draft."
        assert Path("/yearscope/run-id/01.md").read_text(encoding="utf-8") == (
            "Shipped the draft.\n"
        )
        assert not Path("/yearscope/run-id/01.md.tmp").exists()

    def test_returns_none_for_a_missing_summary(self, fs: FakeFilesystem) -> None:
        assert MonthlySummaryStore(Path("/yearscope/run-id")).get(1) is None

    def test_reports_an_empty_existing_summary(self, fs: FakeFilesystem) -> None:
        fs.create_file("/yearscope/run-id/01.md", contents=" \n", encoding="utf-8")

        with pytest.raises(ValueError, match="stored monthly summary is empty"):
            MonthlySummaryStore(Path("/yearscope/run-id")).get(1)

    def test_rejects_an_empty_summary(self, fs: FakeFilesystem) -> None:
        with pytest.raises(ValueError, match="empty summary"):
            MonthlySummaryStore(Path("/yearscope/run-id")).put(1, "  ")

        assert not Path("/yearscope/run-id").exists()

    def test_publishes_a_stream_only_when_it_finishes(self, fs: FakeFilesystem) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))
        target = Path("/yearscope/run-id/01.md")
        temporary = Path("/yearscope/run-id/01.md.tmp")

        with store.writing(1) as draft:
            draft.write("Ship")
            assert store.get(1) is None
            assert not target.exists()
            assert temporary.exists()
            draft.write("ped the draft.")

        assert store.get(1) == "Shipped the draft."
        assert target.read_text(encoding="utf-8") == "Shipped the draft.\n"
        assert not temporary.exists()

    def test_leaves_a_stored_summary_unchanged_when_interrupted(
        self, fs: FakeFilesystem
    ) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))
        store.put(1, "complete")

        with pytest.raises(KeyboardInterrupt), store.writing(1) as draft:
            draft.write("partial")
            raise KeyboardInterrupt

        assert store.get(1) == "complete"
        assert not Path("/yearscope/run-id/01.md.tmp").exists()

    def test_discards_a_failed_attempt_before_retrying(
        self, fs: FakeFilesystem
    ) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))

        with store.writing(1) as draft:
            draft.write("partial")
            draft.reset()
            draft.write("final")

        assert store.get(1) == "final"
        assert not Path("/yearscope/run-id/01.md.tmp").exists()

    def test_does_not_publish_an_empty_stream(self, fs: FakeFilesystem) -> None:
        store = MonthlySummaryStore(Path("/yearscope/run-id"))

        with (
            pytest.raises(ValueError, match="empty summary"),
            store.writing(1) as draft,
        ):
            draft.write("  \n")

        assert store.get(1) is None
        assert not Path("/yearscope/run-id/01.md.tmp").exists()


class TestAdoptLegacySummaries:
    def test_moves_months_from_an_older_note_checksum_folder(
        self, fs: FakeFilesystem
    ) -> None:
        legacy = Path("/yearscope/2026__model-a__English__0123456789ab")
        _legacy_label(legacy, "model-a")
        fs.create_file(legacy / "01.md", contents="kept\n", encoding="utf-8")
        destination = Path("/yearscope/2026__model-a__English__cccccccccccccccc")

        adopt_legacy_summaries(
            Path("/yearscope"),
            destination,
            year=2026,
            model="model-a",
            language="English",
        )

        assert (destination / "01.md").read_text(encoding="utf-8") == "kept\n"
        assert not legacy.exists()

    def test_prefers_the_folder_with_more_months(self, fs: FakeFilesystem) -> None:
        smaller = Path("/yearscope/2026__model-a__English__aaaaaaaaaaaa")
        larger = Path("/yearscope/2026__model-a__English__bbbbbbbbbbbb")
        _legacy_label(smaller, "model-a")
        _legacy_label(larger, "model-a")
        fs.create_file(smaller / "01.md", contents="old\n", encoding="utf-8")
        fs.create_file(larger / "01.md", contents="new\n", encoding="utf-8")
        fs.create_file(larger / "02.md", contents="feb\n", encoding="utf-8")
        destination = Path("/yearscope/2026__model-a__English__cccccccccccccccc")

        adopt_legacy_summaries(
            Path("/yearscope"),
            destination,
            year=2026,
            model="model-a",
            language="English",
        )

        assert (destination / "01.md").read_text(encoding="utf-8") == "new\n"
        assert (destination / "02.md").read_text(encoding="utf-8") == "feb\n"
        assert not smaller.exists()
        assert not larger.exists()

    def test_keeps_a_month_already_in_the_destination(self, fs: FakeFilesystem) -> None:
        legacy = Path("/yearscope/2026__model-a__English__0123456789ab")
        _legacy_label(legacy, "model-a")
        fs.create_file(legacy / "01.md", contents="old\n", encoding="utf-8")
        destination = Path("/yearscope/2026__model-a__English__cccccccccccccccc")
        fs.create_file(destination / "01.md", contents="current\n", encoding="utf-8")

        adopt_legacy_summaries(
            Path("/yearscope"),
            destination,
            year=2026,
            model="model-a",
            language="English",
        )

        assert (destination / "01.md").read_text(encoding="utf-8") == "current\n"
        assert not legacy.exists()

    def test_ignores_a_different_model(self, fs: FakeFilesystem) -> None:
        legacy = Path("/yearscope/2026__model-a__English__0123456789ab")
        _legacy_label(legacy, "other")
        fs.create_file(legacy / "01.md", contents="other\n", encoding="utf-8")
        destination = Path("/yearscope/2026__model-a__English__cccccccccccccccc")

        adopt_legacy_summaries(
            Path("/yearscope"),
            destination,
            year=2026,
            model="model-a",
            language="English",
        )

        assert not destination.exists()
        assert (legacy / "01.md").is_file()

    def test_ignores_an_empty_folder(self, fs: FakeFilesystem) -> None:
        legacy = Path("/yearscope/2026__model-a__English__0123456789ab")
        _legacy_label(legacy, "model-a")
        destination = Path("/yearscope/2026__model-a__English__cccccccccccccccc")

        adopt_legacy_summaries(
            Path("/yearscope"),
            destination,
            year=2026,
            model="model-a",
            language="English",
        )

        assert not destination.exists()
        assert legacy.is_dir()


class TestDiscardConfiguration:
    def test_removes_every_folder_for_the_configuration(
        self, fs: FakeFilesystem
    ) -> None:
        labeled = Path("/yearscope/2026__model-a__English__aaaaaaaaaaaa")
        empty = Path("/yearscope/2026__model-a__English__bbbbbbbbbbbb")
        other = Path("/yearscope/2026__other__English__cccccccccccc")
        _legacy_label(labeled, "model-a")
        _legacy_label(empty, "model-a")
        _legacy_label(other, "other")
        fs.create_file(labeled / "01.md", contents="a\n", encoding="utf-8")
        fs.create_file(other / "01.md", contents="keep\n", encoding="utf-8")
        destination = Path("/yearscope/2026__model-a__English__dddddddddddd")

        discard_configuration(
            Path("/yearscope"),
            destination,
            year=2026,
            model="model-a",
            language="English",
        )

        assert not labeled.exists()
        assert not empty.exists()
        assert (other / "01.md").read_text(encoding="utf-8") == "keep\n"

    def test_does_not_remove_a_different_model_with_the_same_slug(
        self, fs: FakeFilesystem
    ) -> None:
        slug = "m" * 48
        kept = Path(f"/yearscope/2026__{slug}__English__aaaaaaaaaaaa")
        _legacy_label(kept, "m" * 48 + "b")
        fs.create_file(kept / "01.md", contents="keep\n", encoding="utf-8")

        discard_configuration(
            Path("/yearscope"),
            Path(f"/yearscope/2026__{slug}__English__bbbbbbbbbbbb"),
            year=2026,
            model="m" * 48 + "a",
            language="English",
        )

        assert (kept / "01.md").read_text(encoding="utf-8") == "keep\n"


class TestClearRunStore:
    def test_removes_only_the_selected_run(self, fs: FakeFilesystem) -> None:
        fs.create_file("/yearscope/run-a/01.md", contents="a", encoding="utf-8")
        fs.create_file("/yearscope/run-b/01.md", contents="b", encoding="utf-8")

        clear_run_store(Path("/yearscope/run-a"))

        assert not Path("/yearscope/run-a").exists()
        assert Path("/yearscope/run-b/01.md").exists()

    def test_ignores_a_missing_directory(self, fs: FakeFilesystem) -> None:
        clear_run_store(Path("/yearscope/missing"))

        assert not Path("/yearscope/missing").exists()

    def test_removes_a_file_at_the_run_path(self, fs: FakeFilesystem) -> None:
        fs.create_file("/yearscope/run", contents="nope", encoding="utf-8")

        clear_run_store(Path("/yearscope/run"))

        assert not Path("/yearscope/run").exists()
