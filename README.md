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

## Let Minion revise its harness

Use `--self-modify` in a trusted workspace to let Minion change the instructions and conversation context it sends to the model. Without the flag, Minion ignores stored policies and disables policy changes. An enabled run can send workspace instructions to the selected provider. Review them before enabling this in a shared workspace.

```bash
uv run minion --root . --self-modify --llama http://127.0.0.1:8080 --model MODEL "Inspect the policy and test a smaller context for this task."
```

The `harness-policy` tool accepts five actions.

| Action | Behavior |
| --- | --- |
| `inspect` | Show the active policy, its revision, the previous and tested revision IDs, and recovery status. |
| `test` | Propose a complete policy. Check it against a synthetic conversation and return sample context sizes and a revision ID. Nothing is saved. |
| `activate` | Supply the latest successfully tested revision ID from this run. Minion checks it again, saves it, and uses it on the next model turn. |
| `rollback` | Restore the preceding policy. |
| `reset` | Restore the built-in policy. |

`instructions` adds up to 4096 characters after the runtime prompt. `recent_turns` keeps the last 1–128 assistant turns together with their tool results. `tool_chars` caps each ordinary tool response at 256–65536 characters. Zero disables either limit. The system prompt, original task, and successful policy and history responses stay intact. History applies its own 32 KiB JSON limit. Context limits affect outgoing requests only. The loop retains the full conversation for the current run.

For a reproducible example, save the following as `policy.jsonl` and run `uv run minion --root . --self-modify --script policy.jsonl "Try a shorter context"`. The revision ID below belongs to this exact policy. In chat, use the ID from the test result.

```jsonl
{"calls":[{"tool":"harness-policy","action":"test","policy":{"instructions":"Check assumptions.","recent_turns":1,"tool_chars":256}}]}
{"calls":[{"tool":"harness-policy","action":"activate","revision":"5fd0bb30cee4c2bd89fe0a19db51be6c3ecdd83183fe72bb3dc829f0a6228aa2"}]}
{"calls":[{"tool":"harness-policy","action":"inspect"}]}
{"text":"done"}
```

Minion alternates writes between `.minion/harness.json` and `.minion/harness.alt.json`. Each saved policy records the revision it replaced so rollback survives a restart after a runtime fallback. Testing checks the complete UTF-8 file against the 32 KiB storage limit. Run one writer per workspace. On startup Minion checks the contents and conversation behavior of both versions, then uses the newest valid one or the built-in defaults. Explicitly protecting either file or a parent directory blocks policy writes. The revision hash identifies content. It cannot establish who wrote a policy.

If a proposal has the right field types but invalid limits or instructions, the guardian returns a tool error. The model can correct and retest it in the same run. A failed test clears the pending candidate and leaves the active policy unchanged.

The checks verify conversation structure and tool pairing. They cannot predict whether a policy will improve task quality. The policy cannot change sandbox permissions, configured endpoints, model IDs or runtime limits.

### Write a context selector

With `--self-modify`, Minion can write a program that decides which turns to send on the next request. Put the source in the optional `selector` string of a complete policy and set `recent_turns` to zero. The usual test, activation, inspection and rollback actions apply. Omitting the selector preserves the original policy format and revision IDs.

For example, this selector keeps failed turns and the newest read of each path. It keeps a short record of successful commands.

```python
if failed:
    keep()
for call in calls:
    if call.tool == "read" and not seen(call.path):
        remember(call.path)
        keep()
    elif call.tool == "exec":
        brief()
```

Minion interprets this Python subset once per completed turn, newest first, with fresh state for each request. It sends selected turns in their original order. The newest turn is always kept. Older turns default to omission. Each decision covers the assistant message and **all** its tool results together.

| Operation | Meaning |
| --- | --- |
| `keep()` | Retain the turn. Takes precedence over `brief()`. |
| `brief()` | Keep the calls and shorten successful results to their status and any command exit code. Errors and structured history and policy responses are preserved. |
| `age`, `failed`, `chars` | Zero-based turn age, whether any call failed, and total tool result characters. |
| `kept`, `kept_chars` | Count and result characters of newer selected turns after shortening and before `tool_chars` clipping. |
| `for call in calls:` | Inspect `call.tool`, `call.path` (empty if absent), `call.failed` and `call.chars`. |
| `remember(call.path)`, `seen(call.path)` | Record or check an exact path string during the current selection pass. |

Use `if`, `elif`, `else`, boolean operators, single comparisons, and string, integer or boolean literals. As in Python, `and` and `or` short-circuit and return the last operand evaluated. The interpreter only exposes the operations above. It checks even unreachable branches and does not run source through Python's `eval` or `exec`. Imports, arbitrary calls, nested loops, file access, and network access are unavailable.

Source is limited to 4096 characters and 256 syntax nodes. Nodes multiplied by the number of assistant and tool messages must fit a 100,000-unit work limit. A runtime error or budget overrun triggers a `fallback` history event. Minion tries the previous policy, then the built-in defaults. The fallback lasts for this run. Inspect `fallback_reason` and activate a corrected policy or reset to persist a change.

To try a smaller example, save this as `selector.jsonl` and run `uv run minion --root . --self-modify --script selector.jsonl "Keep failed turns and the last two turns"` in a scratch workspace.

```jsonl
{"calls":[{"tool":"harness-policy","action":"test","policy":{"instructions":"","recent_turns":0,"tool_chars":0,"selector":"if failed or age < 2:\n    keep()"}}]}
{"calls":[{"tool":"harness-policy","action":"activate","revision":"515ba40b87961b4e6a151f7ae774491be8598ec34b7647d706720d4732fa7960"}]}
{"text":"done"}
```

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

## Route turns between two models

Use `--adaptive` to let Minion choose between llama.cpp and a frontier model on each turn. The existing single-model modes stay fixed. In adaptive mode, **either provider may receive the projected conversation**, including code, tool results and earlier model responses. Use only endpoints you trust with that data.

With `MINION_API_KEY` set, try a run with at most two frontier requests.

```bash
uv run minion --root . --adaptive \
  --llama http://127.0.0.1:8080 --local-model LOCAL_ID \
  --frontier https://api.openai.com --frontier-model FRONTIER_ID \
  --max-frontier-calls 2 --task-kind tests "Add regression tests for the parser"
```

Both model IDs, both URLs and the call limit are required. Set the limit to zero for a local-only baseline using the same routing history. Zero requires no API key and creates no frontier client. The cap counts attempts, including failures. It does not cap tokens or money. Each attempt also consumes one `--max-steps` slot.

### How the router learns

Use the same `--task-kind` label for comparable work. The default is `general`. The router separates observations by workspace, endpoint pair, model IDs and label. It loads up to 64 matching adaptive runs among the 256 most recent starts. For each context (opening turn, after successful tools, after a tool error), it keeps the last 32 observations, including the current run.

- Start locally. After a local tool error, try the frontier model for recovery. After a frontier tool error, return to local.
- Once there are three local samples in a context, try frontier if local success falls below 80%. Prefer local when both models have enough samples and local does at least as well. After four consecutive frontier calls in that context, probe local again.
- On a transport failure or HTTP 408, 429 or 5xx, retry once with the other model if both limits allow. No tools run on a failed attempt. Refusals and filtered replies end the run.

A successful observation means the model returned a nonblank terminal answer or all requested tools succeeded. A blank answer with no tool calls ends the run as incomplete and retains reported token usage. The router also counts blank terminal answers in older logs as failures. A failed model call, a failed tool or exhausting the step limit on the last tool turn counts against that model. These signals measure execution reliability. They cannot verify correctness, and tool failures can come from the environment. Check actual task results alongside the recorded usage and latency.

Run details expose a `route` on each adaptive model turn and failure. It includes the model, provider, context, reason, sample counts, successes and remaining frontier calls. The API key is sent only to the frontier endpoint.

With `--self-modify`, Minion can propose different thresholds through the existing policy test and activation workflow. For example, this complete policy waits for five samples, targets 90% success and probes local after three frontier calls.

```json
{"instructions":"","recent_turns":0,"tool_chars":0,"routing":{"min_samples":5,"success_target":90,"probe_interval":3}}
```

The sample count and probe interval each accept 1–16. The percentage accepts 1–100. Omitting `routing` restores the defaults. A policy cannot enable adaptive mode or increase the frontier call limit.

## History

A run is written to `.minion/history.sqlite` under `--root`. `minion` protects `.minion`, so the agent cannot write the log.

The log can contain the task, model responses, source code, and tool arguments. Add `.minion/` to the `.gitignore` of a repository you run `minion` in. `minion` does not edit that file for you.

`--history` sets the path. A relative path is under `--root` and must still be inside the workspace after resolution. An absolute path may sit outside the workspace.

The record holds the task, the model id, the source, each model call and tool step, and the status. Latency is in milliseconds. Status is `finished`, `incomplete`, or `max_steps`.

Token counts come from the usage object on that call. `prompt_tokens` and `completion_tokens` are that call's input and output. `prompt_tokens_details.cached_tokens` is stored on its own when the provider sends it. A missing cache field stays empty. A reported zero stays zero. A script records empty usage.

A turn that is cut short, filtered, or refused still stores usage when the response includes it, and it does not run tools. The run's token totals include those calls. If any model call has no usage, the run totals stay empty. The calls that did report usage still keep their own counts.

`history` returns the 10 most recent runs unless you pass `limit` and `offset`. The runs on a page stay in the order they happened. A `run_id` reads that run alone. `limit` and `offset` then select its steps. `step_count` is the number of steps in the run. `step_offset` is the first step in the response. A task, model text, error, or tool argument longer than 4096 characters is cut in the response. The history JSON is at most 32 KiB. When the response is cut to fit, it stays valid JSON and has `"truncated": true`. The log keeps the full text.

Run summaries include `self_modify`, `initial_policy_revision` and, when finished, `final_policy_revision`. Model steps and failures identify the request's `policy_revision`. With self-modification disabled, the recorded revision is the built-in policy. Older records omit fields they never captured.

Successful activation, rollback, reset and startup recovery appear as `policy_transition` steps with an action, `previous_revision` and resulting `policy_revision`. For recovery, the previous revision is the last one recorded for this workspace in an enabled run, or `null` if unknown. Enabled runs store a hash of the resolved workspace path to distinguish workspaces sharing a history database.

A later run can read earlier runs in the same log. A frontier model that calls `history` receives those records, including a task that a local model ran. The result can include source, edits, commands, and earlier model text. Calling `history` sends that text to the model that asked for it.

## Tests

A test run does not need a key.

```bash
uv run --python 3.15 python -m unittest discover -s tests
```
