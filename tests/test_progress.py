from io import StringIO

from yearscope.progress import (
    StatusBlock,
    format_progress_detail,
    format_status_line,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class TestFormatStatusLine:
    def test_aligns_label_and_state(self) -> None:
        assert format_status_line("January", "stored") == "January    stored"
        assert format_status_line("March", "stored") == "March      stored"
        assert format_status_line("Review", "waiting") == "Review     waiting"

    def test_appends_detail(self) -> None:
        assert (
            format_status_line("January", "generating", "22s  4,281 chars")
            == "January    generating  22s  4,281 chars"
        )


class TestFormatProgressDetail:
    def test_shows_elapsed_and_chars_while_generating(self) -> None:
        assert (
            format_progress_detail(elapsed=22, chars=4281, tokens=None, final=False)
            == "22s  4,281 chars"
        )

    def test_prefers_tokens_when_finished(self) -> None:
        assert (
            format_progress_detail(elapsed=22, chars=4281, tokens=1284, final=True)
            == "22s  1,284 tokens"
        )

    def test_keeps_chars_when_finished_without_tokens(self) -> None:
        assert (
            format_progress_detail(elapsed=4, chars=12, tokens=None, final=True)
            == "4s  12 chars"
        )

    def test_shows_only_elapsed_before_text_arrives(self) -> None:
        assert (
            format_progress_detail(elapsed=0, chars=0, tokens=None, final=False) == "0s"
        )


class TestStatusBlock:
    def test_keeps_finished_months_and_a_waiting_review(self) -> None:
        sink = StringIO()
        clock = _Clock()
        status = StatusBlock(sink, clock=clock)

        status.mark_generating(1)
        clock.now = 22
        status.on_progress(chars=4281, tokens=None)
        status.mark_generated(1)
        status.mark_stored(3)

        text = sink.getvalue()
        assert "January    starting    0s" in text
        assert "January    generating  22s  4,281 chars" in text
        assert "January    generated   22s  4,281 chars" in text
        assert "March      stored" in text
        assert "Review     waiting" in text
        assert "summary" not in text

    def test_replaces_chars_with_tokens_when_the_review_finishes(self) -> None:
        sink = StringIO()
        clock = _Clock()
        status = StatusBlock(sink, clock=clock)

        status.mark_stored(1)
        status.mark_review_generating()
        clock.now = 3
        status.on_progress(chars=10, tokens=4)
        status.mark_review_generated()

        assert "Review     generated   3s  4 tokens" in sink.getvalue()

    def test_redraws_the_block_in_place(self) -> None:
        sink = StringIO()
        clock = _Clock()
        status = StatusBlock(sink, live=True, clock=clock)

        status.mark_generating(1)
        clock.now = 4
        status.on_progress(chars=12, tokens=9)
        status.mark_generated(1)

        text = sink.getvalue()
        assert "\x1b[2A" in text
        last = text.split("\x1b[2A")[-1]
        assert "\x1b[2KJanuary    generated   4s  9 tokens\n" in last
        assert "\x1b[2KReview     waiting\n" in last

    def test_suspend_clears_the_block_until_resume(self) -> None:
        sink = StringIO()
        status = StatusBlock(sink, live=True, clock=_Clock())

        status.mark_stored(1)
        status.suspend()
        cleared = sink.getvalue()
        assert cleared.endswith("\x1b[2A")

        status.resume()
        assert sink.getvalue().endswith(
            "\x1b[2KJanuary    stored\n\x1b[2KReview     waiting\n"
        )

    def test_shows_thinking_until_the_answer_arrives(self) -> None:
        sink = StringIO()
        clock = _Clock()
        status = StatusBlock(sink, clock=clock)

        status.mark_generating(1)
        clock.now = 4
        status.on_progress(chars=120, tokens=None, thinking=True)
        clock.now = 9
        status.on_progress(chars=12, tokens=None)
        status.mark_generated(1)

        text = sink.getvalue()
        assert "January    starting    0s" in text
        assert "January    thinking    4s" in text
        assert "120 chars" not in text
        assert "January    generating  9s  12 chars" in text
        assert "January    generated   9s  12 chars" in text

    def test_draws_a_thinking_phase_change_immediately(self) -> None:
        sink = StringIO()
        clock = _Clock()
        status = StatusBlock(sink, live=True, clock=clock)

        status.mark_generating(1)
        status.on_progress(chars=1, tokens=None)
        clock.now = 0.05
        status.on_progress(chars=8, tokens=None, thinking=True)

        assert "thinking" in sink.getvalue()

    def test_throttles_live_character_updates(self) -> None:
        sink = StringIO()
        clock = _Clock()
        status = StatusBlock(sink, live=True, clock=clock)

        status.mark_generating(1)
        status.on_progress(chars=1, tokens=None)
        clock.now = 0.05
        status.on_progress(chars=2, tokens=None)
        drawn = sink.getvalue().count("chars")

        clock.now = 0.1
        status.on_progress(chars=3, tokens=None)

        assert drawn == 1
        assert sink.getvalue().count("3 chars") == 1
