# minion

`minion` runs a coding agent in a workspace. It reads a file, replaces one exact string, and runs a shell command. It can also read a path inside its package and its own run log. You can pass a script of turns, a local llama.cpp server, or a frontier model.

## Run a scripted task

```bash
uv run minion --root . --script turns.jsonl "Fix the greeting"
```

Each line of the script is one model turn.

```json
{"text": "", "calls": [{"tool": "read", "path": "src/app.py"}]}
{"text": "done", "calls": []}
```

Built-in calls include `read`, `edit`, `exec`, `source`, `history`, `save_tool`, `save_skill`, and `skill`. `edit` has `path`, `old`, and `new`. `exec` has `command`.

`source` reads a path inside the minion package and cannot leave it. A directory lists its names. `history` takes an optional `run_id` and no path. With no `run_id` it lists the 10 most recent runs. `limit` and `offset` page that list. `limit` must be from 1 to 50. Pass `run_id` to read that run's steps, paged by the same `limit` and `offset`. The record includes per-call and total `prompt_tokens`, `completion_tokens`, and `cached_tokens`. It has no price. `source` and `history` are read-only.

End the script with a turn that has no calls. If the script runs out before that turn, `minion` exits with status 1.

Do not pass `--model` with `--script`.

The agent can read any path inside the workspace. It cannot write outside the workspace. It cannot write the `minion` package, the history file, or a path you pass with `--protected`.

## Save tools and skills

Minion keeps one catalog per workspace in `.minion/catalog.json`, even with a custom `--history`. Run one writer at a time. Saving an existing name updates it in place. The catalog accepts up to 32 tools and 32 skills. Names match `[a-z][a-z0-9_]{0,31}` and cannot shadow built-ins.

To keep an existing catalog read-only, pass `--protected .minion/catalog.json`. Protecting a parent directory has the same effect. You can still read skills and use saved tools. A history path cannot point to the catalog or a path beneath it.

For example, run this script to save a command and a short procedure.

```jsonl
{"calls":[{"tool":"save_tool","name":"show","description":"Print the input","command":"printf '%s' \"$MINION_INPUT\""},{"tool":"save_skill","name":"review","body":"Read the diff and check the tests."}]}
{"text":"done"}
```

Run a second script in the same workspace to use them.

```jsonl
{"calls":[{"tool":"skill"},{"tool":"skill","name":"review"},{"tool":"show","input":"hello"}]}
{"text":"done"}
```

Scripts validate every call before starting. A chat model can call a new tool on its next turn. It receives saved tool descriptions and skill names. Calling `skill` lists names, and passing a name reads the text. Minion never executes a skill body.

Saved commands use the same Linux sandbox as `exec`. They receive optional input through `MINION_INPUT` (empty by default, up to 4096 characters). Quote it as shown above. Ordinary `exec` leaves the variable unset. Review a workspace's catalog before using it, since a saved tool can run commands and modify workspace files. Keep secrets out of descriptions, skills, and arguments.

## Run against llama.cpp

```bash
uv run minion --root . --llama http://127.0.0.1:8080 --model MODEL "Fix the greeting"
```

`minion` posts each turn to `{base}/v1/chat/completions`. `{base}` is the `--llama` URL. The request includes the `--model` id. `--llama` does not send `MINION_API_KEY`.

## Run against a frontier model

This frontier client is OpenAI chat completions. Set `MINION_API_KEY` to the bearer token. If that variable is unset or empty, `minion` exits with status 2 and does not open a connection.

```bash
MINION_API_KEY=KEY uv run minion --root . --frontier https://api.openai.com --model MODEL "Fix the greeting"
```

`minion` posts each turn to `{base}/v1/chat/completions`. `{base}` is the `--frontier` URL. The request includes the `--model` id.

## History

A run is written to `.minion/history.sqlite` under `--root`. `minion` protects `.minion`, so the agent cannot write the log.

The log can contain the task, model responses, source code, and tool arguments. Add `.minion/` to the `.gitignore` of a repository you run `minion` in. `minion` does not edit that file for you.

`--history` sets the path. A relative path is under `--root` and must still be inside the workspace after resolution. An absolute path may sit outside the workspace.

The record holds the task, the model id, the source, each model call and tool step, and the status. Latency is in milliseconds. Status is `finished`, `incomplete`, or `max_steps`.

Token counts come from the usage object on that call. `prompt_tokens` and `completion_tokens` are that call's input and output. `prompt_tokens_details.cached_tokens` is stored on its own when the provider sends it. A missing cache field stays empty. A reported zero stays zero. A script records empty usage.

A turn that is cut short, filtered, or refused still stores usage when the response includes it, and it does not run tools. The run's token totals include those calls. If any model call has no usage, the run totals stay empty. The calls that did report usage still keep their own counts.

`history` returns the 10 most recent runs unless you pass `limit` and `offset`. The runs on a page stay in the order they happened. A `run_id` reads that run alone. `limit` and `offset` then select its steps. `step_count` is the number of steps in the run. `step_offset` is the first step in the response. A task, model text, error, or tool argument longer than 4096 characters is cut in the response. The history JSON is at most 32 KiB. When the response is cut to fit, it stays valid JSON and has `"truncated": true`. The log keeps the full text.

A later run can read earlier runs in the same log. A frontier model that calls `history` receives those records, including a task that a local model ran. The result can include source, edits, commands, and earlier model text. Calling `history` sends that text to the model that asked for it.

## Tests

A test run does not need a key.

```bash
uv run --python 3.15 python -m unittest discover -s tests
```
