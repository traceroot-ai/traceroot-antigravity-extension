# traceroot for Antigravity

Send Antigravity conversations to traceroot as OpenTelemetry traces. The plugin reads Antigravity's transcript from its hooks and sends completed spans to your traceroot host.

## Requirements

- Antigravity CLI (`agy`) with plugin support.
- Node.js 22 or later on `PATH` when hooks run.
- A traceroot API key.

The plugin is shipped as a ready-to-run JavaScript file. It has no separate dependency installation step.

## Install

Install from a local checkout containing `plugin.json` and `hooks.json`.

```sh
agy plugin install /path/to/traceroot-antigravity-extension
```

Once the plugin files are available on GitHub, install from the repository URL.

```sh
agy plugin install https://github.com/traceroot-ai/traceroot-antigravity-extension
```

Antigravity documents installation from both a local directory and a GitHub repository. See [plugin installation](https://antigravity.google/docs/marketplace/#install-from-your-shell-agy-plugin).

Confirm that the plugin is installed and enabled.

```sh
agy plugin list
```

Plugin hooks run while the plugin is enabled. In an interactive CLI session, use `/hooks` to inspect the active hooks. Use the profile where you installed and enabled the plugin. For headless runs, check that the plugin is enabled and use the smoke check below. See [Antigravity hooks](https://antigravity.google/docs/hooks/) and [headless mode](https://antigravity.google/docs/cli/headless/).

## Configure

Tracing is off by default. It starts only when it is enabled and an API key is configured. Without both, the plugin does not save or send trace data.

Create `~/.gemini/config/traceroot.json` with these settings.

```json
{
  "enabled": true,
  "api_key": "your key from app.traceroot.ai"
}
```

For a self-hosted traceroot instance, set `host_url`. Environment variables override the project config, which overrides your user config. Hook processes might not inherit shell environment variables, so the config file is the reliable way to provide the key.

A project may use `.agents/traceroot.json` for non-secret settings, including `enabled`, `environment`, `user_id`, `max_chars`, `max_request_bytes`, `debug`, and `fail_on_error`. Project config cannot set the API key, host URL, or enable image capture. This prevents a repository you open from redirecting authenticated traces or enabling screenshot upload.

| Setting | Environment variable(s), in precedence order | Default | Purpose |
|---|---|---:|---|
| `enabled` | `TRACE_TO_TRACEROOT` | `false` | Enable tracing. Requires an API key too. |
| `api_key` | `TRACEROOT_ANTIGRAVITY_API_KEY`, `TRACEROOT_API_KEY` | none | traceroot API key. |
| `host_url` | `TRACEROOT_ANTIGRAVITY_HOST_URL`, `TRACEROOT_HOST_URL` | `https://app.traceroot.ai` | traceroot server URL. |
| `environment` | `TRACEROOT_ENVIRONMENT` | none | Optional environment label, such as `staging`. |
| `user_id` | `TRACEROOT_ANTIGRAVITY_USER_ID` | none | Optional user label. |
| `max_chars` | `TRACEROOT_ANTIGRAVITY_MAX_CHARS` | `20000` | Maximum characters for each text field before middle elision. |
| `max_request_bytes` | `TRACEROOT_ANTIGRAVITY_MAX_REQUEST_BYTES` | `12582912` (12 MiB) | Target maximum size for an upload request. |
| `capture_images` | `TRACEROOT_ANTIGRAVITY_CAPTURE_IMAGES` | `false` | Include supported images when enabled. This can send screenshots and other image content. |
| `debug` | `TRACEROOT_ANTIGRAVITY_DEBUG` | `false` | Write diagnostic lines to the debug log. |
| `fail_on_error` | `TRACEROOT_ANTIGRAVITY_FAIL_ON_ERROR` | `false` | Make hook read or send errors visible as a failing hook, for diagnosis. |

For boolean settings, `true` and `1` enable the setting. Other values switch it off. Empty environment variables count as unset. Invalid or non-positive `max_chars` and `max_request_bytes` values use their defaults. A missing or malformed settings file is treated as empty.

## What is sent

When tracing is enabled, the plugin sends prompts, model answers, reasoning text present in the transcript, tool names and inputs, tool outputs and errors, token counts, and available GitHub repository and commit information. Images are omitted unless `capture_images` is enabled.

Long text is middle-elided to the configured `max_chars`, preserving the beginning and end. Secrets printed by a tool, included in a prompt, or returned in output can be sent in the trace. The API key is used for authentication and is not included in traces or debug logs.

## How a turn is traced

Antigravity sends JSON to `PostToolUse` and `Stop` on stdin. The plugin opens the transcript listed by the hook, preferring the full transcript when available. Each `PostToolUse` sends ready model and tool spans. `Stop` closes the turn and sends its root span. The plugin returns `{}` to let Antigravity continue its normal workflow. [Antigravity lifecycle hooks](https://antigravity.google/docs/hooks/)

With `agy` 1.5.25, child hooks included a root conversation ID, and the parent’s subagent tool result included a link to the child transcript. The plugin uses that link to put child spans under the invoking tool in the original turn. Local prompt images recorded by the Antigravity App are read only when image capture is enabled and the file is inside that conversation’s artifact directory.

## Local files and delivery

Delivery state lives beside the transcript so retries can resume from the original conversation.

- `<transcript>.traceroot-sent.json` records accepted spans.
- `<transcript>.traceroot-lock` serializes hooks for one conversation.
- `<transcript>.traceroot-drain-lock` prevents multiple background drainers for one conversation.
- `<transcript>.traceroot-pending/` holds hook work handed off to another run.

A background process can finish handed-off work for up to two minutes. Ordinary failed uploads are retried by a later hook for that conversation. If the last upload fails and the conversation is never used again, unsent spans remain in its transcript and are retried only when a later hook runs for that conversation. Retries reuse span IDs to avoid duplicate traces.

Debug logging is off by default. When enabled, the plugin appends lines to the following file.

```text
~/.gemini/state/traceroot/debug.log
```

The log records hook activity, counts, no-op reasons, and errors.

## Check that it works

1. Confirm Node is available: `node --version` (22 or later).
2. Confirm tracing is enabled and the API key and host are correct in `~/.gemini/config/traceroot.json`.
3. In an interactive `agy` session, confirm the plugin is enabled (`agy plugin list`) and inspect hooks with `/hooks`.
4. Run a short prompt in a workspace, for example: `agy -p "Reply with the word hello."`
5. Look for the conversation trace in traceroot.
6. If no trace appears, set `"debug": true`, run another short prompt in that same conversation, then inspect `~/.gemini/state/traceroot/debug.log`. Check the hook event, configuration, Node availability, host URL, and network/API response.

## Headless runs and CI

Antigravity supports non-interactive prompts with `agy -p`. Its headless documentation says a headless run uses cached credentials; authenticate with an interactive `agy` session first when needed. Plugins can be installed and managed from the shell with `agy plugin install`, `agy plugin list`, `agy plugin enable`, and `agy plugin disable`.

For CI, make sure the plugin is installed and enabled in the profile used by the job, Node 22+ is on `PATH`, the traceroot config file is present in that profile, and Antigravity itself has usable credentials. Run a short smoke prompt.

```sh
agy -p "Reply with the word hello."
```

With the default output format, `-p` prints the agent response to stdout and diagnostics to stderr. Check traceroot for the trace and use the debug log if it is missing. Hook behavior in headless mode can depend on the installed CLI version and profile, so verify it in the target environment before relying on it in a pipeline.

See Google's [Antigravity CLI headless mode documentation](https://antigravity.google/docs/cli/headless/) for authentication, output formats, permissions, and CI examples.

## Development

Run the test suite with Node's built-in test runner.

```sh
node --test
```
