# yearly-review

Summarize daily notes for one year, then draft a year review.

Daily notes are files named like `2026-01-03_Sat.md`: a calendar date, a three-letter English weekday, and a `.md` extension. The tool reads notes directly in the given folder, groups them by month, and asks a language model for a summary of each month. Each summary is written as soon as that month is done, so a run can be stopped after the first few months. If no note has any text, it exits without writing a summary. When every month has been summarized, the same model drafts a year review from those summaries rather than the original notes.

```bash
uv run yearly-review 2026 /path/to/notes --model openai/gpt-4o-mini
uv run yearly-review 2026 /path/to/notes --model ollama/qwen3:8b --param temperature=0.2
uv run yearly-review 2026 /path/to/notes -o 2026-review.md
```

Set `YEARLY_REVIEW_MODEL` instead of passing `--model`. The model id is a LiteLLM `provider/model` string, and that provider's API key must be set in the environment. Thinking is disabled by default (`reasoning_effort="none"`, `drop_params=true`). Pass `--param KEY=VALUE` (or set `YEARLY_REVIEW_MODEL_PARAMS` to a JSON object) to specify or override request parameters for the session, such as `--param 'extra_body={"think": false}'`. Note text is not cached.
