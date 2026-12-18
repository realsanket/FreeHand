# Claude Agent (Experimental)

**Feasibility study only.** Freehand does not register `claude-agent`. There is no login, model picker, default,
CLI check, web, desktop or ACP connection for it. To use Claude with Freehand's editable transcript today, select
the existing `anthropic` provider. Installing the Agent SDK does not change routing or billing.

The Python SDK can carry a tool request and its result. Claude Code still owns the conversation it sends, the
permission checks, tool scheduling and continuation. Freehand cannot safely substitute its own loop using the
public interfaces reviewed in [SDK 0.2.199][release].

## Who owns the next request?

| Interface | History sent next | Tool execution | Loop |
| --- | --- | --- | --- |
| Native Anthropic Messages | Freehand's Messages blocks | Freehand | Freehand |
| Claude Agent SDK probe | Claude Code session plus new input | Test-only MCP handoff to Freehand | Claude runtime |
| [GitHub Copilot SDK](copilot.md) | Import into a new SDK session | Freehand | Freehand requests a turn |
| OpenRouter Chat Completions | Freehand's Chat messages | Freehand | Freehand |

The SDK probe never contacts a model. The table describes the runtime that would sit behind the adapter.
Benchmark numbers for such an adapter would include Claude Code's behavior.

### Disposable sessions

Freehand reloads edits to `transcript.json` after bash, keeps the new assistant call and actual tool result, then
adds harness notes and a status line. The next request must reflect all of these in order, even after switching
providers. Copilot accepts a structured import before inference and declares tools without handlers.

The [Python query interface][input] takes user input. An async iterable can submit several user messages, but the
first can start inference immediately. It has no documented operation to preload arbitrary assistant turns and
paired tool results without running them. Replaying a conversation as one user prompt changes its meaning.
`import_session_to_store` [copies an existing Claude session][import] into storage. [Store entries][storage] must
round-trip unchanged. Constructing them from Freehand messages or rewriting signed reasoning is outside that contract.

### Persistent sessions

[Resume and fork][sessions] can continue an existing Claude session or branch at a saved boundary. A candidate
adapter could map each Freehand session to a Claude session ID, fingerprint the prompt, tool schemas and ordered
history, and record message UUIDs only after each tool call has a result. An unchanged prefix followed by a new
user message is a candidate for resume. Undo to an intact checkpoint could fork. A changed prefix followed by
assistant or tool messages, an imported conversation, or a lost pending call requires an exact rebuild or a stop.

For example, the offline test changes the first user message while the tool is pending. Freehand resumes with
the edit, the original assistant call, its real output, the edit notice and the status line. Completing an MCP
callback can supply the output. It cannot change the earlier message. Forking before the edit loses the later
assistant call and result. Asking Claude to generate that call again could run a command twice.

[OpenCode][opencode] retains Claude Code's base prompt for chats, keeps processes alive for pending MCP calls,
and tracks session checkpoints and fingerprints. Its [design][design] allows a single user message to stand in
for missing history. That fallback conflicts with Freehand's contract. Neither contributor report in
[FreeHand #349][issue] establishes exact history import or independent policy enforcement.

### Tool boundaries and security

- A string `system_prompt` selects a custom prompt. `tools=[]` disables the base tool set. `skills=[]`,
  `setting_sources=[]` and `strict_mcp_config=True` limit discovery. `allowed_tools` grants permissions and
  cannot serve as a tool inventory. The probe requests no permission bypass.
- The [SDK tool][python] is named `mcp__freehand__bash` on the simulated Claude side. Its handler waits for
  Freehand. Only the test's Freehand loop calls bash, including its normal argument checks and `pre_bash` hook.
  An assistant stream event alone must never trigger execution.
- [Turn limits][loop] cap agent turns. Multiple tool calls can occur in one response. A terminal
  `error_max_turns` cannot establish how many requests were made or prevent earlier tool execution.
- A [deferred call][defer] stops before execution. At most one deferred call remains pending. Resume revisits
  the hook and tool flow. Deferral is neither permission to execute outside that flow nor an API to inject the
  finished result. No safe replay after interruption or process failure was established.
- [Managed permissions][permissions] can still require approval or deny an action. A custom MCP tool and
  Claude Code's built-in Bash are different tools. Freehand's shell runs outside the Claude process. The review
  found no public Python guarantee that a managed shell sandbox and command rules would follow it. Even a
  session with unchanged history must fail closed if those controls cannot be enforced.

## Offline verification

Use Python 3.10+ and uv. The optional protocol tests use a POSIX executable script. There is no provider extra
in the project while the feasibility gate is closed. Install the SDK only for the test invocation.

```bash
uv sync --extra dev
uv run pytest -q tests/test_claude_agent.py
uv run --with claude-agent-sdk==0.2.199 pytest -q tests/test_claude_agent.py
uv run pytest -q tests/test_copilot.py
uv run pyflakes src tests .github/scripts
```

With no SDK, the history and provider-switch checks run and four protocol cases skip. If the package version
differs, use the pinned command. If the executable cannot start, check POSIX script execution in the temporary
directory. No Claude binary, login or account is required. Package installation may require network access.

The protocol cases pair the real Python client with [a scripted CLI](../tests/fake_claude_cli.py). They check
the complete rendered prompt argument, tool schema, user input, streaming text and argument deltas, rejection of
an unknown tool, one actual Freehand command, a hook refusal, interruption and deferral. They verify the result
at the fake CLI and parse synthetic usage and cost. The fake CLI supplies the terminal events. These tests cannot
measure native inference counts, effective model-visible tools, model receipt of the prompt or result, actual
billing, or native cancellation and resume behavior.

## Authentication and model selection

The probe starts no authentication flow and reads no Claude credentials. The [SDK overview][overview] describes
API keys and supported cloud authentication. No third-party subscription approval for Freehand has been
established. [Claude Code's terms][legal] distinguish users signing into the official binary from a third-party
product offering subscription access. There is no subscription route, token storage or API billing fallback.

The Python client accepts a model and effort, exposes initialization data via `get_server_info()`, and supports
`get_context_usage()`, `interrupt()`, partial messages and result usage, per-model usage and cost. Context
measurement may make additional requests. Initialization data alone does not establish authentication, account
entitlement or quota. No live catalog, account check, reasoning display, refusal mapping or billing was verified.
The model string in the fixture is synthetic. Python can suppress session writes with
`CLAUDE_CODE_SKIP_PROMPT_HISTORY=1`, which also rules out later disk resume.

Revisit registration when there is a supported way to preserve exact history and enforce external tool policies.
First test the unmodified runtime against an isolated loopback fake service. Count requests and inspect the
actual prompt, tool inventory, parallel calls, edited history and post-interrupt resume before any live test.
Any live check requires explicit authorization and a supported API key.

[release]: https://github.com/anthropics/claude-agent-sdk-python/releases/tag/v0.2.199
[python]: https://code.claude.com/docs/en/agent-sdk/python
[input]: https://code.claude.com/docs/en/agent-sdk/streaming-vs-single-mode
[import]:
  https://github.com/anthropics/claude-agent-sdk-python/blob/v0.2.199/src/claude_agent_sdk/_internal/session_import.py
[storage]: https://code.claude.com/docs/en/agent-sdk/session-storage
[sessions]: https://code.claude.com/docs/en/agent-sdk/sessions
[loop]: https://code.claude.com/docs/en/agent-sdk/agent-loop
[defer]: https://code.claude.com/docs/en/hooks#defer-a-tool-call-for-later
[permissions]: https://code.claude.com/docs/en/agent-sdk/permissions
[overview]: https://code.claude.com/docs/en/agent-sdk/overview
[legal]: https://code.claude.com/docs/en/legal-and-compliance
[opencode]: https://github.com/anomalyco/opencode/pull/58782
[design]: https://github.com/Tarquinen/opencode/blob/claude-agent-provider/specs/v2/claude-agent-provider.md
[issue]: https://github.com/microsoft/FreeHand/issues/349
