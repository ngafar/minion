# minion

`minion` runs a coding agent in a workspace. It reads a file, replaces one exact string, and runs a shell command. You can pass a script of turns, a local llama.cpp server, or a frontier model.

## Run a scripted task

```bash
uv run minion --root . --script turns.jsonl "Fix the greeting"
```

Each line of the script is one model turn.

```json
{"text": "", "calls": [{"tool": "read", "path": "src/app.py"}]}
{"text": "done", "calls": []}
```

A call is `read`, `edit`, or `exec`. `edit` has `path`, `old`, and `new`. `exec` has `command`.

End the script with a turn that has no calls. If the script runs out before that turn, `minion` exits with status 1.

Do not pass `--model` with `--script`.

The agent can read any path inside the workspace. It cannot write outside the workspace. It cannot write the `minion` package or a path you pass with `--protected`.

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

`--history` sets the path. A relative path is under `--root`. An absolute path stays absolute.

The record holds the task, the model id, the steps, the status, and the latency in milliseconds. Token counts come from the usage object on the response. A script records empty usage.

`--input-price` and `--output-price` are USD per million tokens. Pass both or neither. The cost is `(prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000`. Empty usage stores no cost.

## Tests

A test run does not need a key.

```bash
uv run --python 3.15 python -m unittest discover -s tests
```
