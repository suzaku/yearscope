"""Command-line interface for collecting daily notes."""

import argparse
import sys
from pathlib import Path

from yearly_review.notes import group_daily_note_names, list_daily_note_names, render_month_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yearly-review",
        description="Summarize daily notes of a specified year, grouped by month.",
        epilog="Daily note files are named like 2026-01-03_Sat.md. Note contents are not read.",
    )
    parser.add_argument(
        "year",
        type=int,
        help="Year to collect, matching the YYYY prefix of note filenames",
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Folder that contains the daily notes",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write the summary to this file instead of stdout",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.year <= 9999:
        parser.error("year must be between 1 and 9999")

    folder: Path = args.folder
    if not folder.exists():
        print(f"error: folder not found: {folder}", file=sys.stderr)
        return 2
    if not folder.is_dir():
        print(f"error: not a folder: {folder}", file=sys.stderr)
        return 2

    names = list_daily_note_names(folder, args.year)
    document = render_month_summary(args.year, group_daily_note_names(names, args.year))

    output: Path | None = args.output
    if output is None:
        sys.stdout.write(document)
        sys.stdout.flush()
    else:
        try:
            output.write_text(document, encoding="utf-8")
        except OSError as exc:
            print(f"error: could not write {output}: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote {output}", file=sys.stderr)

    noun = "daily note" if len(names) == 1 else "daily notes"
    print(
        f"Collected {len(names)} {noun} for {args.year} from {folder}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
