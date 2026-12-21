# yearscope

Summarize daily notes for one year, then draft a year review.

Daily notes are `.md` files whose names start with a `YYYY-MM-DD` date, such as `2026-01-03.md` or `2026-01-03_Sat.md`. Text after the date is ignored. The tool reads notes directly in the given folder, groups them by month, and asks a language model for a summary of each month. Each summary is stored as soon as that month is done, so a run can be stopped after the first few months and resumed. Summaries are not printed, whether they were just generated or reused. Stderr shows a status block for each month and the year review: waiting, generating (elapsed time and characters), stored, or generated (token count when the model reports it). If no note has any text, it exits without writing a summary. When every month has been summarized, the same model drafts a year review from those summaries rather than the original notes. That review is the only text written to stdout, or to `-o`.

Requires Python 3.12 or newer.

```bash
uvx yearscope 2026 /path/to/notes --model gpt-4o-mini
uvx yearscope 2026 /path/to/notes --model gpt-4o-mini --language Japanese
uvx yearscope 2026 /path/to/notes --model anthropic/claude-sonnet-5
uvx yearscope 2026 /path/to/notes --model ollama/qwen4:35b-a3b --param temperature=0.2
uvx yearscope 2026 /path/to/notes -o 2026-review.md
uvx yearscope 2026 /path/to/notes --fresh
```

`pip install yearscope` also works. In a checkout of this repository, use `uv run` instead of `uvx`.

Set `YEARSCOPE_MODEL` instead of passing `--model`. OpenAI model ids need `OPENAI_API_KEY`. An `anthropic/` id, such as `anthropic/claude-sonnet-5`, uses the Anthropic Messages API and needs `ANTHROPIC_API_KEY`. An `ollama/` id, such as `ollama/qwen4:35b-a3b`, selects a model from a local Ollama server at `http://localhost:11434/v1` and does not need an API key. `--base-url` or `YEARSCOPE_BASE_URL` overrides the endpoint; a port of `11434` is also treated as Ollama.

Thinking is disabled by default when the model allows it. OpenAI models that accept it get `reasoning_effort="none"`; models that reject that value get the lowest effort they accept, and models with no reasoning control, such as `gpt-4o-mini`, are left unchanged. Anthropic models get `thinking: {"type": "disabled"}` when that model accepts it, or the lowest accepted setting when it does not. Qwen4 on Ollama otherwise thinks at `high`; the request sends `reasoning_effort="none"`, which Ollama maps to thinking off. Pass `--param KEY=VALUE` (or set `YEARSCOPE_MODEL_PARAMS` to a JSON object) to override that for the session, such as `--param reasoning_effort=low` or `--param temperature=0.2`.

`--language` sets the language of the monthly summaries and the year review. Without it, yearscope uses the locale (`LC_ALL`, then `LC_MESSAGES`, then `LANG`) and falls back to English. An empty value is an error. The resolved language is written into both prompts before they are sent.

Monthly summaries are stored under `~/.yearscope` on Unix-like systems, or in the platform's local application-data directory on Windows. Each run has a folder identified by checksums of the daily note names and contents, both rendered prompts, and the model name. The rendered prompts include the output language, so a different language selects a different folder. Matching summaries are used directly on later runs; changing any of those inputs selects a different run folder. Model parameters and API endpoint are intentionally not part of the identity. Pass `--fresh` to discard the stored summaries for the current inputs and regenerate them.

## License

[MIT](LICENSE)
