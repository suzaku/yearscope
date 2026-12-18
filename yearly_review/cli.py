"""Command-line interface for a year review of daily notes."""

import argparse
import calendar
from collections.abc import Mapping, Sequence
from functools import partial
import json
import os
from pathlib import Path
import sys
from typing import Any

from yearly_review.cache import (
    MonthSummaryCache,
    clear_month_summary_cache,
    default_cache_dir,
)
from yearly_review.llm import CompletesPrompt, build_request_params, open_language_model
from yearly_review.notes import group_daily_note_names, list_daily_note_names
from yearly_review.prompts import month_summary_prompt_checksum
from yearly_review.review import complete_year_review, render_year_review, review_year
from yearly_review.summarize import (
    MonthSummary,
    complete_month_summary,
    load_month_notes,
    notes_have_text,
    render_month_update,
    summarize_month,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yearly-review",
        description="Summarize daily notes of a specified year, then draft a year review.",
        epilog=(
            "Daily note files are named like 2026-01-03_Sat.md. "
            "Each month is summarized with LiteLLM (thinking disabled by default) "
            "and written as soon as it is done, so a run can be stopped after the "
            "first few months. Monthly summaries are cached as local files, versioned "
            "by the checksum of the month-summary prompt, so editing the year-review "
            "prompt does not rerun them. When every month is summarized, those "
            "summaries are turned into a year review."
        ),
    )
    parser.add_argument(
        "year",
        type=int,
        help="Year to review, matching the YYYY prefix of note filenames",
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Folder that contains the daily notes",
    )
    parser.add_argument(
        "--model",
        help=(
            "LiteLLM model id, such as openai/gpt-4o-mini or ollama/qwen3:8b. "
            "Defaults to the YEARLY_REVIEW_MODEL environment variable"
        ),
    )
    parser.add_argument(
        "--param",
        dest="params",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Session request parameter passed to LiteLLM (VALUE is parsed as JSON "
            "when valid, e.g. reasoning_effort=none or 'extra_body={\"think\": false}'). "
            "Overrides YEARLY_REVIEW_MODEL_PARAMS and may be repeated"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write the summaries and year review to this file instead of stdout",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help=(
            "Empty the monthly summary cache before running, forcing monthly "
            "summaries to be regenerated"
        ),
    )
    return parser


def resolve_model(flag: str | None) -> str | None:
    """Return the model id from the flag or YEARLY_REVIEW_MODEL."""
    chosen = (flag or os.environ.get("YEARLY_REVIEW_MODEL", "")).strip()
    return chosen or None


def _parse_param_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def resolve_request_params(param_flags: Sequence[str] | None = None) -> dict[str, Any]:
    """Resolve session request parameters from env JSON and ``--param`` flags."""
    resolved: dict[str, Any] = {}
    env_raw = os.environ.get("YEARLY_REVIEW_MODEL_PARAMS", "").strip()
    if env_raw:
        try:
            loaded = json.loads(env_raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid YEARLY_REVIEW_MODEL_PARAMS JSON: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError("YEARLY_REVIEW_MODEL_PARAMS must be a JSON object")
        resolved.update(loaded)

    for item in param_flags or ():
        key, sep, raw_value = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"invalid --param {item!r}; expected KEY=VALUE")
        resolved[key] = _parse_param_value(raw_value)

    build_request_params(resolved)
    return resolved


def _report_month(month: int, count: int, *, cached: bool = False) -> None:
    noun = "note" if count == 1 else "notes"
    action = "Using cached summary for" if cached else "Summarizing"
    print(
        f"{action} {calendar.month_name[month]} ({count} {noun})...",
        file=sys.stderr,
        flush=True,
    )


def _open_model(
    model_flag: str | None,
    request_params: Mapping[str, Any],
) -> CompletesPrompt | None:
    """Open the session model, or print an error and return None."""
    model = resolve_model(model_flag)
    if model is None:
        print(
            "error: pass --model or set YEARLY_REVIEW_MODEL",
            file=sys.stderr,
        )
        return None
    return open_language_model(model, params=request_params)


def _write_summary_text(output: Path | None, text: str, *, first: bool) -> None:
    if output is None:
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    with output.open("w" if first else "a", encoding="utf-8") as sink:
        sink.write(text)


def _write_year_review(
    year: int,
    summaries: list[MonthSummary],
    output: Path | None,
    lm: CompletesPrompt,
) -> None:
    """Draft a year review from the finished summaries and append it."""
    noun = "monthly summary" if len(summaries) == 1 else "monthly summaries"
    print(
        f"Reviewing {year} ({len(summaries)} {noun})...",
        file=sys.stderr,
        flush=True,
    )
    review = review_year(year, summaries, partial(complete_year_review, lm))
    # The monthly document already ends with a newline.
    _write_summary_text(
        output,
        "\n" + render_year_review(year, review),
        first=False,
    )


def _summarize_months_stream(
    year: int,
    folder: Path,
    groups: Sequence[tuple[int, Sequence[str]]],
    model_flag: str | None,
    request_params: Mapping[str, Any],
    output: Path | None,
    cache: MonthSummaryCache,
) -> tuple[int, list[MonthSummary]]:
    """Read, summarize, and write each non-blank month in order.

    A month already stored for this month-summary prompt checksum is not sent
    to the model. Note edits do not invalidate that file. The model is still
    opened before the first month is written, because the year review needs it.
    """
    month_iter = load_month_notes(folder, groups)
    summaries: list[MonthSummary] = []
    lm: CompletesPrompt | None = None

    while True:
        try:
            item = next(month_iter, None)
        except OSError as exc:
            print(f"error: could not read notes: {exc}", file=sys.stderr)
            return 1, summaries
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1, summaries

        if item is None:
            break
        month, notes = item
        if not notes_have_text(notes):
            continue

        cached = cache.get(year, month)
        try:
            if lm is None:
                lm = _open_model(model_flag, request_params)
                if lm is None:
                    return 2, summaries
            if cached is not None:
                _report_month(month, len(notes), cached=True)
                summary = MonthSummary(month=month, summary=cached)
            else:
                _report_month(month, len(notes))
                summary = summarize_month(
                    year, month, notes, partial(complete_month_summary, lm)
                )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1, summaries
        except Exception as exc:
            print(f"error: could not summarize notes: {exc}", file=sys.stderr)
            return 1, summaries

        _write_summary_text(
            output,
            render_month_update(year, summary, first=not summaries),
            first=not summaries,
        )
        summaries.append(summary)
        if cached is None:
            try:
                cache.put(year, month, summary.summary)
            except OSError as exc:
                print(f"error: could not write summary cache: {exc}", file=sys.stderr)
                return 1, summaries

    if summaries:
        assert lm is not None
        try:
            _write_year_review(year, summaries, output, lm)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1, summaries
        except OSError:
            raise
        except Exception as exc:
            print(f"error: could not review the year: {exc}", file=sys.stderr)
            return 1, summaries

    return 0, summaries


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.year <= 9999:
        parser.error("year must be between 1 and 9999")

    try:
        request_params = resolve_request_params(args.params)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    folder: Path = args.folder
    if not folder.exists():
        print(f"error: folder not found: {folder}", file=sys.stderr)
        return 2
    if not folder.is_dir():
        print(f"error: not a folder: {folder}", file=sys.stderr)
        return 2

    cache_dir = default_cache_dir()
    if args.clear_cache:
        try:
            clear_month_summary_cache(cache_dir)
        except OSError as exc:
            print(f"error: could not clear summary cache: {exc}", file=sys.stderr)
            return 1
        print(
            f"Cleared monthly summary cache ({cache_dir})",
            file=sys.stderr,
            flush=True,
        )

    names = list_daily_note_names(folder, args.year)
    groups = group_daily_note_names(names, args.year)
    if not groups:
        return 0

    cache = MonthSummaryCache(cache_dir, month_summary_prompt_checksum())
    try:
        code, summaries = _summarize_months_stream(
            args.year,
            folder,
            groups,
            args.model,
            request_params,
            args.output,
            cache,
        )
    except KeyboardInterrupt:
        return 130  # 128 + SIGINT
    except OSError as exc:
        target = args.output if args.output is not None else "stdout"
        print(f"error: could not write {target}: {exc}", file=sys.stderr)
        return 1

    if code != 0 or not summaries:
        return code

    if args.output is not None:
        print(f"Wrote {args.output}", file=sys.stderr)

    noun = "daily note" if len(names) == 1 else "daily notes"
    print(
        f"Collected {len(names)} {noun} for {args.year} from {folder}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
