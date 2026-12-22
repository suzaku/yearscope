"""Command-line interface for a year review of daily notes."""

import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import click

from yearscope.llm import CompletesPrompt, LanguageModel, build_request_params
from yearscope.notes import group_daily_note_names, list_daily_note_names
from yearscope.progress import StatusBlock
from yearscope.prompts import (
    MONTH_SUMMARY_SYSTEM_PROMPT,
    YEAR_REVIEW_SYSTEM_PROMPT,
    render_system_prompt,
)
from yearscope.review import complete_year_review, render_year_review, review_year
from yearscope.storage import (
    MonthlySummaryStore,
    SummaryDraft,
    adopt_legacy_summaries,
    default_data_dir,
    discard_configuration,
    locate_run_store,
    write_run_label,
)
from yearscope.summarize import (
    MonthSummary,
    complete_month_summary,
    load_month_notes,
    notes_have_text,
    summarize_month,
)

_PATH = click.Path(path_type=Path, readable=False)


@click.command(
    name="yearscope",
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog=(
        "Daily note files start with a YYYY-MM-DD date, like 2026-01-03.md "
        "or 2026-01-03_Sat.md. Text after the date is ignored. "
        "Each month is summarized with a chat model. Summaries are stored as "
        "soon as each month is done and are not printed, so a run can be stopped "
        "after the first "
        "few months. A status block on stderr shows each month and the year "
        "review as waiting, starting, thinking, generating, stored, or "
        "generated. "
        "Monthly summaries "
        "are stored under ~/.yearscope (or "
        "the platform's local data directory) in a folder named with the year, "
        "the model, the output language, and a short checksum of the prompts. "
        "The output language comes from "
        "--language, then the locale, then English, and is part of those prompts. "
        "Notes are not part of the cache. Stored months are reused on later runs. "
        "Pass --fresh to regenerate them. When every month is "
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
        "e.g. temperature=0.2 or thinking_effort=low). Fields the OpenAI "
        "SDK does not accept are still sent to the model. Overrides "
        "YEARSCOPE_MODEL_PARAMS and may be repeated"
    ),
)
@click.option(
    "--language",
    help=(
        "Language for the monthly summaries and year review. "
        "Defaults to the locale, then English"
    ),
)
@click.option(
    "-o",
    "--output",
    type=_PATH,
    help="Write the year review to this file instead of stdout",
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
    language: str | None,
    output: Path | None,
    fresh: bool,
) -> int:
    """Summarize daily notes of a specified year, then draft a year review."""
    try:
        request_params = resolve_request_params(params)
        output_language = resolve_output_language(language)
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
        month_prompt = render_system_prompt(
            MONTH_SUMMARY_SYSTEM_PROMPT, output_language
        )
        year_prompt = render_system_prompt(YEAR_REVIEW_SYSTEM_PROMPT, output_language)
        data_dir = default_data_dir()
        run_store, digest = locate_run_store(
            data_dir,
            model_name,
            year=year,
            language=output_language,
            month_prompt=month_prompt,
            year_prompt=year_prompt,
        )
        if fresh:
            discard_configuration(
                data_dir,
                run_store,
                year=year,
                model=model_name,
                language=output_language,
            )
            print(
                f"Starting fresh monthly summaries ({run_store})",
                file=sys.stderr,
                flush=True,
            )
        else:
            adopt_legacy_summaries(
                data_dir,
                run_store,
                year=year,
                model=model_name,
                language=output_language,
            )
        write_run_label(
            run_store,
            model=model_name,
            language=output_language,
            folder=folder,
            notes=len(names),
            digest=digest,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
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
            month_prompt,
            year_prompt,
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


def resolve_output_language(flag: str | None) -> str:
    """Return the output language from the flag, the locale, or English.

    An explicit flag is used as given. Otherwise the POSIX message locale is
    read from ``LC_ALL``, then ``LC_MESSAGES``, then ``LANG``. Empty, ``C``,
    and ``POSIX`` values are skipped. A regional locale stays a BCP 47 tag.
    """
    if flag is not None:
        chosen = flag.strip()
        if not chosen:
            raise ValueError("output language is empty")
        return chosen
    for key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        language = _language_from_locale(os.environ.get(key, ""))
        if language is not None:
            return language
    return "English"


def _language_from_locale(value: str) -> str | None:
    """Return a BCP 47 tag, or None for an empty, C, or POSIX locale."""
    token = value.strip().split(".", 1)[0].split("@", 1)[0]
    if token in ("", "C", "POSIX"):
        return None
    return token.replace("_", "-")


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


class _SummaryRecorder:
    """Forward streamed month text into the open store draft."""

    def __init__(self) -> None:
        self._write: Callable[[str], None] | None = None
        self._reset: Callable[[], None] | None = None

    def attach(self, draft: SummaryDraft) -> None:
        self._write = draft.write
        self._reset = draft.reset

    def detach(self) -> None:
        self._write = None
        self._reset = None

    def __call__(self, text: str) -> None:
        if self._write is not None:
            self._write(text)

    def reset(self) -> None:
        if self._reset is not None:
            self._reset()


def _open_model(
    model_flag: str | None,
    request_params: Mapping[str, Any],
    base_url_flag: str | None = None,
    status: StatusBlock | None = None,
    on_text: _SummaryRecorder | None = None,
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
        on_progress=None if status is None else status.on_progress,
        on_text=on_text,
    )


def _write_summary_text(
    output: Path | None,
    text: str,
    *,
    first: bool,
    status: StatusBlock | None = None,
) -> None:
    on_terminal = output is None and sys.stdout.isatty()
    if on_terminal and status is not None:
        status.suspend()
    try:
        if output is None:
            sys.stdout.write(text)
            sys.stdout.flush()
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w" if first else "a", encoding="utf-8") as sink:
            sink.write(text)
    finally:
        if on_terminal and status is not None:
            status.resume()


def _write_year_review(
    year: int,
    summaries: list[MonthSummary],
    output: Path | None,
    lm: CompletesPrompt,
    status: StatusBlock,
    year_prompt: str,
) -> None:
    """Draft a year review from the finished summaries and append it."""
    status.mark_review_generating()
    try:
        review = review_year(
            year,
            summaries,
            partial(complete_year_review, lm, system=year_prompt),
        )
    except BaseException:
        status.deactivate()
        raise
    status.mark_review_generated()
    _write_summary_text(
        output,
        render_year_review(year, review),
        first=True,
        status=status,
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
    month_prompt: str,
    year_prompt: str,
) -> tuple[int, list[MonthSummary]]:
    """Read and summarize each non-blank month, storing it before the next.

    A stored month is reused. Notes are not part of the cache. The summary
    text is not printed. The model is still opened before the first month,
    because the year review needs it.
    """
    month_iter = load_month_notes(folder, groups)
    summaries: list[MonthSummary] = []
    lm: CompletesPrompt | None = None
    status = StatusBlock(sys.stderr, live=sys.stderr.isatty())
    recorder = _SummaryRecorder()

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
            stored = store.get(month)
        except (OSError, UnicodeError, ValueError) as exc:
            print(f"error: could not read stored summary: {exc}", file=sys.stderr)
            return 1, summaries

        try:
            if lm is None:
                lm = _open_model(
                    model_flag, request_params, base_url_flag, status, recorder
                )
                if lm is None:
                    return 2, summaries
            if stored is not None:
                status.mark_stored(month)
                summary = MonthSummary(month=month, summary=stored)
            else:
                status.mark_generating(month)
                try:
                    with store.writing(month) as draft:
                        recorder.attach(draft)
                        try:
                            summary = summarize_month(
                                year,
                                month,
                                notes,
                                partial(
                                    complete_month_summary, lm, system=month_prompt
                                ),
                            )
                            if not draft.received:
                                draft.write(summary.summary)
                        finally:
                            recorder.detach()
                except BaseException:
                    status.deactivate()
                    raise
                status.mark_generated(month)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1, summaries
        except OSError as exc:
            print(f"error: could not store monthly summary: {exc}", file=sys.stderr)
            return 1, summaries

        summaries.append(summary)

    if summaries:
        assert lm is not None
        try:
            _write_year_review(year, summaries, output, lm, status, year_prompt)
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
