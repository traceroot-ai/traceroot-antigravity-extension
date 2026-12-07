# traceroot-antigravity-extension

traceroot observability plugin for Antigravity. Every Antigravity turn shows up in traceroot as one trace:

```
AGENT  Antigravity Turn         prompt in, final answer out
├─ LLM   <model>                one per model step
│   ├─ TOOL  run_command        tool input, output, exit code, error
│   └─ TOOL  invoke_subagent
│       └─ AGENT  Antigravity Subagent    its own LLM and TOOL spans
└─ LLM   <model>
```

A turn is one prompt from you and everything the agent does for it. Tool spans take the tool's name, such as `run_command`. The model's thinking goes in the LLM span's metadata.

## How it works

Antigravity runs `hooks/traceroot_hook.py` on three hook events:

| Hook | What the plugin does |
|---|---|
| `SessionStart` | Saves a small note and makes sure the background worker runs |
| `PostToolUse` | Saves a note: which chat, which step, the time, the error if any |
| `Stop` | Reads the transcript, saves each finished turn, sends it |

A subagent's `Stop` counts as a recording hook. Its note is saved under the main chat, so a subagent never gets its own trace. The plugin does not use `PreToolUse`, because a wrong reply from that hook can block a tool.

Antigravity writes the chat to a transcript file, one JSON line per step. The plugin reads the full transcript when it exists. It takes the prompt, each model step, each tool call, the output, the times and the token counts from there. The notes hold no tool output. Notes live in `~/.gemini/state/traceroot/<conversation_id>/`. Only your own user account can open that folder. A chat's folder is removed after 30 days without use.

Antigravity writes the token counts for each model step. Each LLM span gets its own counts. Antigravity leaves cached tokens out of the input count, so the plugin sends input plus cache read as the input. If a step has no counts, traceroot estimates them from the text. traceroot works out the cost from the model name. Antigravity adds the thinking level to that name, as in `gemini-4-hydrogen-high`. The plugin sends the plain name, so traceroot finds the price, and puts the level in the LLM span's metadata.

Antigravity can fire `Stop` before the final answer is in the transcript. The plugin waits up to 2 seconds for it. If the answer comes later, the worker sends the turn again with the answer.

A failed tool is marked as an error. A command that exits with a code other than 0 counts as failed. A turn that stopped with an error or hit a limit is marked as an error at the top. A cancelled turn is not.

Only turns since the plugin's first hook in a chat are sent, and only turns active in the last 24 hours. Old chats never flood traceroot.

A turn you make while tracing is off is never sent, also not after you turn tracing on again. Turns that were already pending wait, and go out if tracing is on again within 24 hours.

### Live steps

While a turn runs, the background worker sends the steps that are done, so you can watch the turn in traceroot. It never sends the top span while the turn runs, because traceroot reads that span as "this trace is done". When the turn ends, the plugin sends the whole turn again. The span ids stay the same, so traceroot keeps one copy.

### Subagents

A subagent is a helper agent that the main agent starts with an `invoke_subagent` call. Its steps sit under that call, in the same trace. The span shows the subagent's id, type and role. The plugin finds the subagent's transcript from the id in the call's output. It never opens a path that came from tool output.

Subagents of subagents nest the same way, up to 10 levels deep. There is no limit on how many a turn can have. A subagent the plugin cannot find or read is left out, and the rest of the turn is still sent.

If the main agent stops before a subagent is done, the turn is sent right away. The worker sends the later steps as they finish. When the last subagent is done, the whole turn is sent again.

### Sending

A turn counts as sent only when traceroot accepts it. If the send fails (offline, server error, timeout), the turn stays in `pending/`. The next `Stop` or the worker sends it again, for up to 24 hours and at most 50 turns per chat. A resend reuses the same span ids. Pending turns only go out with the same API key and host they were saved under.

A big turn goes out in parts of at most 12 MiB and 1,024 spans. If a send stops halfway, the next try sends only the parts that are missing. One send gives up after about 5 seconds in the `Stop` hook and about 20 seconds in the worker.

The worker starts from a recording hook, or from a `Stop` that leaves work to do. There is one worker per host and API key. It runs for about two minutes, checks for live steps, missed stops and pending turns, and waits up to 15 seconds between checks. Antigravity does not wait for it.

Tracing never blocks Antigravity. The hook catches every error, prints `{}` and exits 0. The one exception is `fail_on_error`, which is for testing.

## Install

1. Get an API key from your traceroot workspace.
2. Create `~/.gemini/config/traceroot.json`:

   ```json
   { "api_key": "tr-...", "host_url": "https://app.traceroot.ai" }
   ```

   Env vars win over the file. Antigravity started from the Dock does not see shell env vars, so the file is the safer choice.
3. Install the plugin from a local checkout, or from the repo:

   ```bash
   agy plugin install /path/to/traceroot-antigravity-extension
   agy plugin install https://github.com/traceroot-ai/traceroot-antigravity-extension
   ```

   To check the plugin files first, run `agy plugin validate .` in the checkout.

Tracing is on as soon as an API key is set. With no key, nothing is sent. The plugin saves nothing for a new chat, and only the time for a chat it already knows.

The recording hooks need only plain `python3` 3.9 or newer, with no extra packages. The `Stop` hook and the worker use [`uv`](https://docs.astral.sh/uv/) to install their packages on first run. The first hook starts that setup in the background, so `Stop` does not wait for it. Without `uv`, they fall back to `python3`, which needs Python 3.11+ and `pip install traceroot`. Stock macOS ships Python 3.9, so install `uv` there.

## Config

The settings come from env vars, then the project file, then `~/.gemini/config/traceroot.json`. The first one that is set wins.

| Key (file / env) | Default | Meaning |
|---|---|---|
| `api_key` / `TRACEROOT_API_KEY` | none | Required. No key, no tracing |
| `host_url` / `TRACEROOT_HOST_URL` | `https://app.traceroot.ai` | traceroot host |
| `enabled` / `TRACEROOT_ENABLED` | `true` | `false`, `0`, `no` or `off` turns tracing off |
| `environment` / `TRACEROOT_ENVIRONMENT` | none | Environment name on every span, e.g. `staging` |
| `user_id` / `TRACEROOT_PLUGIN_USER_ID` | none | User id on every span |
| `max_chars` / `TRACEROOT_PLUGIN_MAX_CHARS` | `20000` | Truncate each input/output, middle elided |
| `max_request_bytes` / `TRACEROOT_PLUGIN_MAX_REQUEST_BYTES` | `12582912` (12 MiB) | Largest request sent to traceroot |
| `capture_images` / `TRACEROOT_PLUGIN_CAPTURE_IMAGES` | `false` | Send images in spans. See below |
| `debug` / `TRACEROOT_PLUGIN_DEBUG` | `false` | Log to `~/.gemini/state/traceroot/debug.log` |
| `fail_on_error` / `TRACEROOT_PLUGIN_FAIL_ON_ERROR` | `false` | Exit 1 when a hook hits a problem. For testing |

For `capture_images`, `debug` and `fail_on_error`, the values `1`, `true` and `yes` turn the setting on.

### Project file

A project can have its own `.agents/traceroot.json`. It can set `enabled`, `environment`, `user_id`, `max_chars`, `max_request_bytes`, `debug` and `fail_on_error`. For example, to turn tracing off in one repo:

```json
{ "enabled": false }
```

It can never set `api_key`, `host_url` or `capture_images`. Those keys are ignored. A repo you open cannot send your traces somewhere else or start sending your images.

### Images

Images are off by default. With `capture_images` on, PNG, JPEG, GIF and WebP images are sent whole, and `max_chars` cuts only the text around them. An image in your prompt goes in the LLM span that got the prompt. A tool's image goes in that tool span's output. Every other place shows a short note, like `[image: see first model call]`. An image over 5 MiB, or one that makes a span over 8 MiB, becomes a note that says so. The plugin only reads image files inside that chat's own folder.

### Secrets

The plugin does not hide secrets. If a tool prints a secret, the secret is in the trace. The plugin never writes the API key to the debug log.

## Develop

```bash
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Lint and format follow the TraceRoot repo's ruff rules. CI also runs a recording hook under Python 3.9.

Feed a hook payload by hand. This one needs an API key in `~/.gemini/config/traceroot.json`, and it writes a note to `~/.gemini/state/traceroot/`:

```bash
echo '{"hookEventName":"PostToolUse","conversationId":"c1","rootConversationId":"c1","stepIdx":2,"toolCall":{"name":"run_command","args":{}},"result":"x"}' \
  | python3 hooks/traceroot_hook.py
```

## Not covered yet

- Turns from before you installed the plugin.
- A cancelled turn that got no `Stop`, in a chat you never use again. Its finished steps are in traceroot, but not its top span.
- Windows. The plugin needs `sh`.
- Small model calls Antigravity makes on its own, like naming the chat. They are not in the transcript.
- Some paths are not tested on a real run yet: a message you send while the agent works, cancelling a turn in the app, and a chat with images.

## License

Apache-2.0. See [LICENSE](LICENSE).
