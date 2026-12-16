# minion

`minion` runs a coding agent in a workspace. This build reads a file, replaces one exact string, and runs a shell command. It does not call a model. You pass a script of turns with `--script`.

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

The agent can read any path inside the workspace. It cannot write outside the workspace. It cannot write the `minion` package or a path you pass with `--protected`.

## Tests

```bash
uv run --python 3.15 python -m unittest discover -s tests
```
