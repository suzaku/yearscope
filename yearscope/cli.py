"""Command-line interface for a year review of daily notes."""

import calendar
import json
import os
import sys
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import click

from yearscope.llm import CompletesPrompt, LanguageModel, build_request_params
from yearscope.notes import group_daily_note_names, list_daily_note_names
from yearscope.review import complete_year_review, render_year_review, review_year
from yearscope.storage import (
    MonthlySummaryStore,
    clear_run_store,
    default_data_dir,
    summary_run_id,
)
from yearscope.summarize import (
    MonthSummary,
    complete_month_summary,
    load_month_notes,
    notes_have_text,
    render_month_update,
    summarize_month,
)

_PATH = click.Path(path_type=Path, readable=False)


@click.command(
    name="yearscope",
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog=(
        "Daily note files start with a YYYY-MM-DD date, like 2026-01-03.md "
        "or 2026-01-03_Sat.md. Text after the date is ignored. "
        "Each month is summarized with a chat model, with thinking disabled "
        "when that model allows it, and written as soon as it is done, so a run "
        "can be stopped after the "
        "first few months. Monthly summaries are stored under ~/.yearscope (or "
        "the platform's local data directory) in a folder identified by the notes, "
        "both prompts, and model name. Matching existing summaries are reused; "
        "pass --fresh to start that run from scratch. When every month is "
        "summarized, those "
        "summaries are turned into a year review."
    ),
)
@click.argument(
    "year",
    type=click.IntRange(1, 9999),
    help="Year to review, matching the YYYY-MM-DD prefix of note filenames",
)
@click.argument(
    "folder",
    type=_PATH,
    help="Folder that contains the daily notes",
)
@click.option(
    "--model",
    help=(
        "Model id, such as gpt-4o-mini, anthropic/claude-sonnet-5, "
        "or ollama/qwen4:35b-a3b. Defaults to the YEARSCOPE_MODEL environment variable"
    ),
)
@click.option(
    "--base-url",
    help=(
        "API base URL. Defaults to YEARSCOPE_BASE_URL. An ollama/ model "
        "id uses http://localhost:11434/v1 when this is unset. Otherwise the "
        "OpenAI SDK uses OPENAI_BASE_URL or the OpenAI API"
    ),
)
@click.option(
    "--param",
    "params",
    multiple=True,
    metavar="KEY=VALUE",
    help=(
        "Chat completion parameter (VALUE is parsed as JSON when valid, "
        "e.g. temperature=0.2 or reasoning_effort=low). Overrides the "
        "default thinking control, YEARSCOPE_MODEL_PARAMS, and may be repeated"
    ),
)
@click.option(
    "-o",
    "--output",
    type=_PATH,
    help="Write the summaries and year review to this file instead of stdout",
)
@click.option(
    "--fresh",
    is_flag=True,
    help=(
        "Discard stored monthly summaries for these exact inputs and regenerate them"
    ),
)
def cli(
    year: int,
    folder: Path,
    model: str | None,
    base_url: str | None,
    params: tuple[str, ...],
    output: Path | None,
    fresh: bool,
) -> int:
    """Summarize daily notes of a specified year, then draft a year review."""
    try:
        request_params = resolve_request_params(params)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not folder.exists():
        print(f"error: folder not found: {folder}", file=sys.stderr)
        return 2
    if not folder.is_dir():
        print(f"error: not a folder: {folder}", file=sys.stderr)
        return 2

    names = list_daily_note_names(folder, year)
    groups = group_daily_note_names(names)
    if not groups:
        return 0

    model_name = resolve_model(model) or ""
    try:
        run_store = default_data_dir() / summary_run_id(folder, names, model_name)
        if fresh:
            clear_run_store(run_store)
            print(
                f"Starting fresh monthly summaries ({run_store})",
                file=sys.stderr,
                flush=True,
            )
    except OSError as exc:
        print(f"error: could not prepare monthly summaries: {exc}", file=sys.stderr)
        return 1

    try:
        code, summaries = _summarize_months_stream(
            year,
            folder,
            groups,
            model_name or None,
            request_params,
            base_url,
            output,
            MonthlySummaryStore(run_store),
        )
    except KeyboardInterrupt:
        return 130  # 128 + SIGINT
    except OSError as exc:
        target = output if output is not None else "stdout"
        print(f"error: could not write {target}: {exc}", file=sys.stderr)
        return 1

    if code != 0 or not summaries:
        return code

    if output is not None:
        print(f"Wrote {output}", file=sys.stderr)

    noun = "daily note" if len(names) == 1 else "daily notes"
    print(
        f"Collected {len(names)} {noun} for {year} from {folder}",
        file=sys.stderr,
    )
    return 0


def resolve_model(flag: str | None) -> str | None:
    """Return the model id from the flag or YEARSCOPE_MODEL."""
    chosen = (flag or os.environ.get("YEARSCOPE_MODEL", "")).strip()
    return chosen or None


def resolve_base_url(flag: str | None) -> str | None:
    """Return the API base URL from the flag or YEARSCOPE_BASE_URL."""
    chosen = (flag or os.environ.get("YEARSCOPE_BASE_URL", "")).strip()
    return chosen or None


def _parse_param_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def resolve_request_params(param_flags: Sequence[str] | None = None) -> dict[str, Any]:
    """Resolve session request parameters from env JSON and ``--param`` flags."""
    resolved: dict[str, Any] = {}
    env_raw = os.environ.get("YEARSCOPE_MODEL_PARAMS", "").strip()
    if env_raw:
        try:
            loaded = json.loads(env_raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid YEARSCOPE_MODEL_PARAMS JSON: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError("YEARSCOPE_MODEL_PARAMS must be a JSON object")
        resolved.update(loaded)

    for item in param_flags or ():
        key, sep, raw_value = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"invalid --param {item!r}; expected KEY=VALUE")
        resolved[key] = _parse_param_value(raw_value)

    build_request_params(resolved)
    return resolved


def _report_month(month: int, count: int, *, stored: bool = False) -> None:
    noun = "note" if count == 1 else "notes"
    action = "Using existing summary for" if stored else "Summarizing"
    print(
        f"{action} {calendar.month_name[month]} ({count} {noun})...",
        file=sys.stderr,
        flush=True,
    )


def _open_model(
    model_flag: str | None,
    request_params: Mapping[str, Any],
    base_url_flag: str | None = None,
) -> CompletesPrompt | None:
    """Open the session model, or print an error and return None."""
    model = resolve_model(model_flag)
    if model is None:
        print(
            "error: pass --model or set YEARSCOPE_MODEL",
            file=sys.stderr,
        )
        return None
    return LanguageModel(
        model=model,
        params=dict(request_params),
        base_url=resolve_base_url(base_url_flag),
    )


def _write_summary_text(output: Path | None, text: str, *, first: bool) -> None:
    if output is None:
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    output.parent.mkdir(parents=True, exist_ok=True)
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
    base_url_flag: str | None,
    output: Path | None,
    store: MonthlySummaryStore,
) -> tuple[int, list[MonthSummary]]:
    """Read, summarize, and write each non-blank month in order.

    A stored month is reused only for the same notes, prompts, and model. The
    model is still opened before the first month is written, because the year
    review needs it.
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

        try:
            stored = store.get(year, month)
        except (OSError, UnicodeError, ValueError) as exc:
            print(f"error: could not read stored summary: {exc}", file=sys.stderr)
            return 1, summaries

        try:
            if lm is None:
                lm = _open_model(model_flag, request_params, base_url_flag)
                if lm is None:
                    return 2, summaries
            if stored is not None:
                _report_month(month, len(notes), stored=True)
                summary = MonthSummary(month=month, summary=stored)
            else:
                _report_month(month, len(notes))
                summary = summarize_month(
                    year, month, notes, partial(complete_month_summary, lm)
                )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1, summaries

        if stored is None:
            try:
                store.put(year, month, summary.summary)
            except OSError as exc:
                print(f"error: could not store monthly summary: {exc}", file=sys.stderr)
                return 1, summaries

        _write_summary_text(
            output,
            render_month_update(year, summary, first=not summaries),
            first=not summaries,
        )
        summaries.append(summary)

    if summaries:
        assert lm is not None
        try:
            _write_year_review(year, summaries, output, lm)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1, summaries

    return 0, summaries


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the command, returning its exit code."""
    try:
        return cli(argv, prog_name="yearscope", standalone_mode=False)
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
