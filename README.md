# yearscope

Generate a year review based on daily notes.

Although I use my Obsidian daily notes when testing, there's nothing Obsidian-specific except the assumption that daily notes are files in a folder whose names start with a `YYYY-MM-DD` date.


## Quickstart

```bash
uvx yearscope 2026 /path/to/notes --model ollama/qwen4:35b-a3b -o ~/Docoments/2026-review.md

# Explicitly specify the output language
uvx yearscope 2026 /path/to/notes --model ollama/qwen4:35b-a3b --language Chinese

# Setting a lower thinking effort to speed up local model
uvx yearscope 2026 /path/to/notes --model ollama/qwen4:35b-a3b --param thinking_effort=low
```

`pip install yearscope` also works. In a checkout of this repository, use `uv run` instead of `uvx`.

Set `YEARSCOPE_MODEL` instead of passing `--model`. OpenAI model ids need `OPENAI_API_KEY`. An `anthropic/` id, such as `anthropic/claude-sonnet-5`, uses the Anthropic Messages API and needs `ANTHROPIC_API_KEY`. An `ollama/` id, such as `ollama/qwen4:35b-a3b`, selects a model from a local Ollama server at `http://localhost:11434/v1` and does not need an API key. `--base-url` or `YEARSCOPE_BASE_URL` overrides the endpoint; a port of `11434` is also treated as Ollama.

Pass `--param KEY=VALUE` to set chat completion parameters for the session, such as `--param temperature=0.2` or `--param reasoning_effort=low`. Parameters the OpenAI SDK does not accept, such as `thinking_effort`, are still sent in the request body. `YEARSCOPE_MODEL_PARAMS`, a JSON object, supplies the same parameters; `--param` overrides it.

`--language` sets the language of the monthly summaries and the year review. Without it, yearscope uses the locale (`LC_ALL`, then `LC_MESSAGES`, then `LANG`) and falls back to English. The resolved language is written into both prompts before they are sent.

Monthly summaries are stored under `~/.yearscope` on Unix-like systems, or in the platform's local application-data directory on Windows. Each run has a folder named `{year}__{model}__{language}__{checksum}`, for example `2026__ollama-qwen4-35b-a3b__zh-CN__3f2a9c1b8e04`. The checksum covers both rendered prompts and the model name. Notes are not part of it: a yearly review assumes those notes are already frozen. The rendered prompts include the output language, so a different language selects a different folder. Characters that are not safe in a folder name are replaced in the model and language portions. Stored months are reused on later runs. Changing the model, language, or prompts selects a different folder. Model parameters and API endpoint are intentionally not part of the identity. `meta.json` in the folder records the model, language, notes folder, note count, full checksum, and when the folder was last used. Pass `--fresh` to discard the stored summaries for the current configuration and regenerate them.

## License

[MIT](LICENSE)
