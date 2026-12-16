# yearly-review

Summarize daily notes for one year, grouped by month.

Daily notes are files named like `2026-01-03_Sat.md`: a calendar date, a three-letter English weekday, and a `.md` extension. The year and month come from the filename. Note contents are not read.

```bash
uv run yearly-review 2026 /path/to/notes
uv run yearly-review 2026 /path/to/notes -o 2026-review.md
```

Only files directly in the given folder are collected. The summary lists how many notes were collected in each month that has notes.
