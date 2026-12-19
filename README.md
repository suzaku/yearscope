# yearscope

Summarize daily notes for one year, then draft a year review.

Daily notes are `.md` files whose names start with a `YYYY-MM-DD` date, such as `2026-01-03.md` or `2026-01-03_Sat.md`. Text after the date is ignored. The tool reads notes directly in the given folder, groups them by month, and asks a language model for a summary of each month. Each summary is written as soon as that month is done, so a run can be stopped after the first few months. If no note has any text, it exits without writing a summary. When every month has been summarized, the same model drafts a year review from those summaries rather than the original notes.

Requires Python 3.12 or newer.

```bash
uvx yearscope 2026 /path/to/notes --model openai/gpt-4o-mini
uvx yearscope 2026 /path/to/notes --model ollama/qwen3:8b --param temperature=0.2
uvx yearscope 2026 /path/to/notes -o 2026-review.md
uvx yearscope 2026 /path/to/notes --clear-cache
```

`pip install yearscope` also works. In a checkout of this repository, use `uv run` instead of `uvx`.

Set `YEARSCOPE_MODEL` instead of passing `--model`. The model id is a LiteLLM `provider/model` string, and that provider's API key must be set in the environment. Thinking is disabled by default (`reasoning_effort="none"`, `drop_params=true`). Pass `--param KEY=VALUE` (or set `YEARSCOPE_MODEL_PARAMS` to a JSON object) to specify or override request parameters for the session, such as `--param 'extra_body={"think": false}'`.

Monthly summaries are cached as local files under `$XDG_CACHE_HOME/yearscope/month-summaries`, or `~/.cache/yearscope/month-summaries` when that variable is unset. The cache is versioned only by the SHA-256 checksum of `yearscope/prompts/month_summary.md`. Editing `year_review.md`, the daily notes, or `--model` does not rerun monthly summaries. Pass `--clear-cache` to empty the cache before running. Note text is not cached.

## License

[MIT](LICENSE)
