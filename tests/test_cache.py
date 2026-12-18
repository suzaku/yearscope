from pathlib import Path

import pytest
from pyfakefs.fake_filesystem import FakeFilesystem

from yearly_review.cache import (
    MonthSummaryCache,
    clear_month_summary_cache,
    default_cache_dir,
)


class TestDefaultCacheDir:
    def test_uses_xdg_cache_home(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XDG_CACHE_HOME", "/xdg-cache")
        assert default_cache_dir() == Path("/xdg-cache/yearly-review/month-summaries")

    def test_falls_back_to_the_home_cache_directory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.setattr("yearly_review.cache.Path.home", lambda: Path("/home/satoru"))
        assert default_cache_dir() == Path("/home/satoru/.cache/yearly-review/month-summaries")

    def test_ignores_a_blank_xdg_cache_home(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XDG_CACHE_HOME", "  ")
        monkeypatch.setattr("yearly_review.cache.Path.home", lambda: Path("/home/satoru"))
        assert default_cache_dir() == Path("/home/satoru/.cache/yearly-review/month-summaries")


class TestMonthSummaryCacheGet:
    def test_returns_a_stored_summary(self, fs: FakeFilesystem) -> None:
        cache = MonthSummaryCache(Path("/cache"), "v1")
        cache.put(2026, 1, "Shipped the draft.")

        assert cache.get(2026, 1) == "Shipped the draft."

    def test_misses_when_the_prompt_checksum_differs(self, fs: FakeFilesystem) -> None:
        MonthSummaryCache(Path("/cache"), "v1").put(2026, 1, "January summary")

        assert MonthSummaryCache(Path("/cache"), "v2").get(2026, 1) is None

    def test_misses_a_missing_file(self, fs: FakeFilesystem) -> None:
        cache = MonthSummaryCache(Path("/cache"), "v1")

        assert cache.get(2026, 1) is None

    def test_misses_an_empty_summary(self, fs: FakeFilesystem) -> None:
        fs.create_file("/cache/v1/2026/01.md", contents="  \n", encoding="utf-8")

        assert MonthSummaryCache(Path("/cache"), "v1").get(2026, 1) is None

    def test_strips_a_stored_summary(self, fs: FakeFilesystem) -> None:
        fs.create_file("/cache/v1/2026/01.md", contents="  hello\n", encoding="utf-8")

        assert MonthSummaryCache(Path("/cache"), "v1").get(2026, 1) == "hello"


class TestMonthSummaryCachePut:
    def test_writes_the_summary_under_the_prompt_checksum(self, fs: FakeFilesystem) -> None:
        MonthSummaryCache(Path("/cache"), "abc").put(2026, 1, "  Shipped it.\n")

        path = Path("/cache/abc/2026/01.md")
        assert path.read_text(encoding="utf-8") == "Shipped it.\n"
        assert not path.with_suffix(".md.tmp").exists()

    def test_replaces_a_stored_summary(self, fs: FakeFilesystem) -> None:
        cache = MonthSummaryCache(Path("/cache"), "v1")
        cache.put(2026, 1, "old summary")
        cache.put(2026, 1, "new summary")

        assert cache.get(2026, 1) == "new summary"

    def test_rejects_an_empty_summary(self, fs: FakeFilesystem) -> None:
        cache = MonthSummaryCache(Path("/cache"), "v1")

        with pytest.raises(ValueError, match="empty summary"):
            cache.put(2026, 1, "  ")

        assert not Path("/cache/v1").exists()


class TestClearMonthSummaryCache:
    def test_removes_every_prompt_version(self, fs: FakeFilesystem) -> None:
        fs.create_file("/cache/aaa/2026/01.json", contents="{}", encoding="utf-8")
        fs.create_file("/cache/bbb/2026/02.json", contents="{}", encoding="utf-8")

        clear_month_summary_cache(Path("/cache"))

        assert not Path("/cache").exists()

    def test_ignores_a_missing_directory(self, fs: FakeFilesystem) -> None:
        clear_month_summary_cache(Path("/cache"))

        assert not Path("/cache").exists()

    def test_removes_a_file_at_the_cache_path(self, fs: FakeFilesystem) -> None:
        fs.create_file("/cache", contents="nope", encoding="utf-8")

        clear_month_summary_cache(Path("/cache"))

        assert not Path("/cache").exists()
