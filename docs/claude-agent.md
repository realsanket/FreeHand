# Claude through Claude Code (`claude_agent`)

With the `claude_agent` setting, the `anthropic` provider sends each model request through the official Claude Code
runtime (the Claude Agent SDK) instead of calling the Messages API itself. Freehand keeps the loop: Claude Code is
started for one reply, is handed Freehand's whole conversation, sends it to the model once, and exits. The tool
calls of the reply come back unexecuted and Freehand runs them, as with every other provider.

```json
{"provider": "anthropic", "claude_agent": true}
```

Put that in `~/.freehand/config.json` (see [config.md](config.md)); it applies to new sessions. It needs:

- an Anthropic API key, from `ANTHROPIC_API_KEY` or `freehand login anthropic`. **No Claude sign-in is read or
  offered**: see [Authentication](#authentication);
- the `claude` executable on `PATH`, or named by `FREEHAND_CLAUDE_CLI`. Checked with Claude Code 2.1.353;
- the Claude Agent SDK that has `single_inference()` in Freehand's own Python environment (3.10+). That function
  is not in a released SDK yet. It is on the branch `feat/harness-owned-turns` of
  `github.com/realsanket/claude-agent-sdk-python`. From a checkout of Freehand, with that branch checked out
  beside it: `uv run --with-editable ../claude-agent-sdk-python freehand`.

Without the setting nothing changes: the provider does not import any of this. With it, the model list is still
read from the API directly with the same key; only the model requests go through Claude Code.

## What stays Freehand's, and what Claude Code adds

| | With `claude_agent` |
| --- | --- |
| Loop, turn limit, retries | Freehand's. One model request for each of Freehand's model calls; Claude Code is told to retry nothing |
| Transcript | Freehand's `transcript.json`, edits included. Claude Code keeps no session: nothing is written under its configuration directory |
| Tools | Freehand's declarations and Freehand's execution, with its hooks. Claude Code has no tool of its own and runs none |
| System prompt | Freehand's, unchanged, as the third system block. Claude Code puts two blocks of its own before it: an attribution line and `You are a Claude agent, built on Anthropic's Claude Agent SDK.` |
| Tool names | The model is offered `mcp__freehand__bash`, with Freehand's description and schema. The transcript keeps `bash` |
| Compaction | Freehand's. Claude Code's own is switched off; an over-long request comes back as the API's error and Freehand compacts |
| `max_output_tokens`, effort, `reasoning_summary` | Freehand's values reach the request |
| Other request fields | Claude Code's: `metadata`, its `anthropic-beta` values, where the cache marks go, `temperature: 1` when thinking is off |
| Stop, restart | Stopping kills the adapter and Claude Code with it. Every call starts from the transcript, so a lost process or a new Freehand process loses nothing |
| Usage | The API's input, cache-read, cache-write and output tokens, priced by Freehand as for `anthropic` |

Not available with the setting, and refused with a message rather than dropped: `request_extra`, `gateway`,
`accounts`, `parallel_tool_calls: false`, any `auth` but the API key, and `status_line: false` (Claude Code adds a
line of its own after tool results that no text follows; the status line is that text). The prompt-cache keep-alive
is off, because it would be a request of Freehand's beside the runtime.

A harness note that Freehand keeps as a `system` message goes to the model as user text: Claude Code takes no
mid-conversation system message. Claude Code does not turn thinking off for Opus 5.5, Sonnet 5.5, Haiku 5.5 and
the Fable models, whatever it is asked ([environment variables][env], `MAX_THINKING_TOKENS`).

This is not a model-only provider and should not be described as one. Three things keep it from that:
the two system blocks and the tool-name prefix above, which no documented switch removes (the attribution block
alone has one, `CLAUDE_CODE_ATTRIBUTION_HEADER=0`, left at its default here); the import itself, which writes
Claude Code's transcript format, an internal format ([session storage][storage] documents store entries as
opaque); and the end of a reply that was cut off, described below.

## How one call works

1. [`Anthropic.send`](../src/freehand/runtime/providers.py) (line 1526) hands the call to
   [`ClaudeTurn`](../src/freehand/runtime/claude_turn.py) when the setting is on. `ClaudeTurn.body` (line 182)
   builds the request with `Anthropic.params`, so the messages, the tools and the prompt are the ones the direct
   provider would send.
2. A stdlib [`Bridge`](../src/freehand/runtime/claude_turn.py) (line 60) passes it as one JSON line to
   `python -m freehand.claude_turn`, the [adapter](../src/freehand/claude_turn.py) that holds the SDK. It is the
   counterpart of [`copilot_bridge.py`](../src/freehand/copilot_bridge.py), which imports history with
   `history.import_conversation` (line 199) and asks for one turn with `max_tool_turns=1` (line 208).
3. The adapter calls the SDK's `single_inference()`. It writes the conversation as transcript rows into an
   in-memory session store, resumes that session with `CLAUDE_CODE_RESUME_INTERRUPTED_TURN=1` so that Claude Code
   continues without a prompt, declares Freehand's tools on an in-process MCP server whose handlers refuse to
   run, and sets `max_turns=1`, a `PreToolUse` hook and a permission callback that both deny, `--bare` and
   `--no-session-persistence`.
4. The reply is read from the raw stream events. Anything that is not exactly one reply to this conversation is
   discarded with an error Freehand does not retry: a second model request, a tool that ran, a compaction, a
   sub-agent, tool calls that differ between the stream and Claude Code's parsed message, repeated ids.

`max_turns=1` limits Claude Code's loop, not its requests. What bounds the requests:

| Claude Code would, by itself | What prevents it | Measured |
| --- | --- | --- |
| retry a failed request (10 times by default: 11 attempts for one 401) | `CLAUDE_CODE_MAX_RETRIES=0`; Freehand's own retry rules apply | 1 attempt for 400, 401, 500, 529 |
| summarize an over-long conversation in requests of its own and answer the summary | `DISABLE_AUTO_COMPACT=1`, `DISABLE_COMPACT=1` | 1 request, the API's 400 returned |
| retry a 400 without thinking blocks or pre-release fields | `CLAUDE_CODE_DISABLE_REPLAYED_THINKING_PROBE=1`, `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` | 1 request |
| fall back to a non-streaming request | `CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1` | 1 request |
| ask the model to go on after `max_tokens`, or after a refusal | no documented switch: the adapter stops Claude Code when the stop reason arrives | 0 of 60 follow-ups sent |

The last row is a race that the adapter has always won, not a guarantee. A reply that ends that way is returned
without its tool calls, and Freehand handles it as it does for `anthropic`.

## Measurements

Claude Code 2.1.353, the SDK branch above, macOS, a scripted Messages API on the same machine, 2026-12-19.

Imported conversations, one `single_inference()` call each:

| Conversation | Model requests | Tools run | Sent as written | Time, starting Claude Code included |
| --- | --- | --- | --- | --- |
| a first message | 1 | 0 | yes | 0.13 s |
| several turns of text | 1 | 0 | yes | 0.11 s |
| a tool result, then a note | 1 | 0 | yes | 0.11 s |
| parallel results after a signed thinking block | 1 | 0 | yes | 0.11 s |
| an image, a failed result, an edited history | 1 | 0 | yes | 0.12 s |

Without `--bare` each case was still one request, but Claude Code added `<system-reminder>` blocks of its own to
the conversation: four when it ended with the person's text, one when it ended with tool results. That is why bare
mode is not a choice here. In both modes Claude Code left no file in its configuration directory.

How the user rows are cut decides whether Claude Code changes them. Tool results in a row of their own followed
by one row with all the text arrive as written. Text spread over two rows gets a newline added to the first. A
last row that holds results and text gets the newline and `Continue from where you left off.` after it. Results
with nothing after them get that line too. The SDK writes only the first layout and reports the last case.

From one disposable call to the next, the system blocks, the tools and the earlier messages were unchanged over
three calls of a growing conversation (3, 5 and 7 messages), with cache marks on the second and third system block
and the last message: the prompt cache has a stable prefix to read.

Five ways to get a model's next action out of Claude Code, for a model that wants two commands and then answers:

| Approach | Requests until the host has the action | Requests in all | Commands run by | Loop | History | Native tool calls |
| --- | --- | --- | --- | --- | --- | --- |
| one inference in a disposable runtime (this setting) | 1 | 2 | the host | host | host | yes, both |
| a native call deferred by a hook | 1 | 1, stopped | nobody yet | Claude Code | Claude Code | yes, one pending |
| validated structured output | 1 | 1 | the host | host | Claude Code within a run | no: JSON through a `StructuredOutput` tool |
| MCP callback handoff ([the hybrid](#earlier-prototype-hybrid-session)) | not separable | 2 | the host, inside Claude Code's loop | Claude Code | Claude Code | yes |
| a persistent session | 2 | 3 with a second prompt | the host, inside Claude Code's loop | Claude Code | Claude Code | yes |

A JSON next action is not a tool call: it carries one action, no thinking block to replay and no call ids.
Resuming a deferred call runs it inside Claude Code ([#1060][i1060], [#993][i993], [typescript #532][t532]).

What reaches the request for Freehand's sampling settings:

| Freehand asks for | On the wire |
| --- | --- |
| `max_output_tokens`, or the model's maximum | the same `max_tokens` (4096, 20000, 64000, 128000 checked) |
| adaptive thinking with an effort | `thinking: {"type": "adaptive"}` and the same `output_config.effort` |
| `reasoning_summary` | `thinking.display: "summarized"`; Claude Code then also sends a `context_management` that keeps all thinking |
| no thinking (a model that predates adaptive thinking) | `thinking: {"type": "disabled"}` and `temperature: 1` |

The TypeScript SDK (0.3.353) was checked as an isolated sidecar. It starts the same executable over the same
protocol and offers no other way in: a `sessionStore` with `resume` gave the same single request and the same
history; a row with `shouldQuery: false` can only add user text, which is joined to the next prompt; an assistant
row over stdin is refused by Claude Code (`Expected message role 'user', got 'assistant'`). Its `toolAliases`
option, which the Python SDK lacked ([#980][i980]), redirects a tool name the model emits to a host tool. It does
not rename the tools the model is offered, so it does not remove the `mcp__freehand__` prefix.

## Authentication

Claude Code is given the API key Freehand resolved, the address from `api_base`, and a configuration directory of
Freehand's own (`~/.freehand/claude-agent`). The adapter is started without any `ANTHROPIC_*` or `CLAUDE_*`
variable of the person's environment, and bare mode reads no OAuth sign-in and no keychain. The person's own
Claude Code settings, sessions, memory files and sign-in are neither read nor written, and a test holds that.

There is no subscription route. Anthropic's [terms][legal] say that developers building on the Agent SDK "should
use API key authentication", and that Anthropic "does not permit third-party developers to offer Claude.ai login
into their own applications, or to route requests through Free, Pro, Max, or Ultra plan credentials on behalf of
their users". The [SDK overview][overview] says the same "unless previously approved". Until Anthropic approves
it for Freehand, [#349][issue] stays open, and this setting bills the API key like `anthropic` does.

Freehand's shell runs outside Claude Code. A sandbox or permission rule that an organization manages for Claude
Code does not govern it. Do not use the setting where such controls are required.

## Requirements against the evidence

| Requirement | Result | Why |
| --- | --- | --- |
| System prompt ownership | partly | Freehand's prompt is exact, after two blocks of Claude Code's |
| Conversation source of truth | passed | the transcript is the only copy; every request equals it, block for block |
| Agent loop ownership | passed | request counts equal Freehand's model calls in every test |
| Tool execution | passed | no tool ran in Claude Code; unknown and built-in tool names are answered by Freehand |
| Permissions and hooks | partly | Freehand's apply; Claude Code's managed controls do not reach Freehand's shell |
| Structured history import | passed for text, images, tool calls and results, signed thinking | through an internal format; not for a `system` message in the conversation or a tail of bare tool results |
| Inference boundaries | partly | observable on the stream and controlled by documented switches, except the cut-off reply |
| Session recovery | passed | lost adapter, stop during a reply, stop during a command, new process |
| Native tool execution | passed | none is authorized and none happens |
| Subscription authentication | not authorized | see above; not built, not tested |
| Compatibility across Claude Code versions | unverified | one version checked; the tests are the contract to run on an upgrade |
| The live API | unverified | no test sends a request to a billed API |

## What is in the SDK, and what is in Freehand

In the SDK branch, because they need its transport, its session store and its control protocol:
`single_inference()` and its errors (`_internal/single_inference.py`, the switches at line 99, the function at
line 375), `conversation_to_session_entries()`, `import_conversation_to_store()` and `validate_conversation()`
(`_internal/conversation_import.py`, the row layout at line 58), and the `tool_aliases` option (`types.py` line
2852, sent in `initialize` at `_internal/query.py` line 615). They use what the SDK already had: the store-backed
resume (`_internal/session_resume.py` line 142) and `--resume`, `--max-turns` and extra flags
(`_internal/transport/subprocess_cli.py` lines 882, 825, 989). Nothing in Claude Code itself is changed, and a
method added to the wrapper adds no feature to the runtime: every behavior above is the unmodified executable's.

In Freehand: the setting, the request, the key and address, the retry rules, the stream display, the process
handling. What upstream would have to add for this to stop depending on internals: a documented history import
([#848][i848]), a documented single-inference mode that never continues a cut-off reply, and tool names without
the prefix. [OpenCode's provider][opencode] made the other choice: Claude Code runs the loop there.

## Tests

```bash
uv run pytest -q tests/test_claude_turn.py                     # 24 tests, need nothing else
FREEHAND_TEST_CLAUDE_CLI="$(command -v claude)" uv run --with-editable ../claude-agent-sdk-python \
  pytest -q tests/test_claude_turn.py                          # 37, with the official executable
```

The second form drives the unmodified executable against a [scripted Messages API](../tests/fake_providers.py)
on this machine with a synthetic key. It checks, for every request the service receives: the prompt, the tools,
the conversation block for block, the model, `max_tokens`, and that no text of Claude Code's own was sent. The
cases cover parallel calls, tool names Freehand does not have, a cut-off reply and a refusal, retries, an
overflow compacted by Freehand, an edited transcript, a lost adapter and a new process, stopping during a reply
and during a command, moving between the direct provider and this one, usage, and the person's own Claude Code
being left alone. The SDK branch has its own contract tests (`tests/test_single_inference_runtime.py`).

## Earlier prototype: hybrid session

This prototype predates the setting above and is kept as it was. Nothing registers it: there is no login, model
picker, default, CLI check, web, desktop or ACP connection for it. It answers a different question: what if Claude
Code keeps the loop and calls back into Freehand for each tool. It was written against the public interfaces of
[SDK 0.2.199][release], and its tests pin that version.

The hybrid design accepts Claude Code as the authority for continuation. It does not depend on importing
Freehand history. The caller submits one new prompt per turn to a long-lived Python SDK client. Claude Code
schedules calls and decides when to continue. Only its final result closes the turn. The experiment never
invokes Freehand's normal model loop alongside the Claude runtime.

- [The bridge](../src/freehand/claude_bridge.py) starts an SDK client with a new UUID or an explicit resume
  ID. It requests Freehand's prompt, disables optional tool discovery and checks the connected MCP inventory.
  It exposes model choices from initialization, streams SDK events to an observer and records reported usage
  and cost by turn. These observations are not an entitlement check or a bill.
- [The host](../src/freehand/runtime/claude.py) holds the Freehand session lock and stores the native UUID,
  Freehand session ID, directory, model, configuration and instruction fingerprints, last completed turn,
  tool IDs and pending state under `claude_agent` in session metadata. The visible Chat-shaped transcript is
  a local record. No part of it is resubmitted as an artificial user prompt.
- The host saves an execution record before bash. Only a matching assistant call, pre-tool hook, permission
  callback and MCP request can dispatch the command. The first implementation accepts one outstanding call.
  Changed arguments, overlapping requests and reused IDs stop the experiment. No approval callback is
  installed by default. Only the test harness approves the specific calculator commands.
- Freehand validates the arguments and runs its existing `tool_bash` with `pre_bash_hook`. The bridge sends
  the returned text and a success or error flag to MCP. Interrupting stops the host and calls the SDK's
  `interrupt()`. A pending or partially completed turn blocks reopening even if the command may have finished.
  Inspect the working directory before starting a new session. There is no crash-time exactly-once guarantee.
- Resume compares the local transcript, configuration and a fingerprint of messages read via the SDK's public
  `get_session_messages()`. A mismatch stops the session. Restore the original history or start a new conversation.
  Automatic fork, cross-provider migration and reconciling divergent histories are unsupported. The driver
  does not alter native session files or reasoning blocks.

The Python SDK runs in the test host and starts the official CLI as a subprocess. There is no production
Freehand bridge process or connection. The test reconnects by tearing down the client and CLI, then constructing
a new Freehand agent and SDK client against the saved session. The calculator commands are scripted, and their
outputs come from actual files and processes in a temporary project.

### Running the hybrid checks

Use a POSIX host with Python 3.12 and uv. The SDK is optional and pinned for these commands. No Claude login
or API key is needed. The native checks require an unmodified Claude Code executable and an environment that
permits local TCP listeners. Use an isolated test machine with external network access disabled after installing
dependencies. Do not run these tests in a managed environment that prohibits custom gateways or external shells.

```bash
uv sync --extra dev
uv run --with claude-agent-sdk==0.2.199 pytest -q tests/test_claude_agent_integration.py
FREEHAND_TEST_CLAUDE_CLI="$(command -v claude)" \
  uv run --with claude-agent-sdk==0.2.199 pytest -q tests/test_claude_agent_integration.py
```

The [scripted peer](../tests/fake_claude_hybrid.py) exercises the actual Python SDK's stdio, hook, permission
and MCP exchanges. It simulates native session history for the public history reader. The four prompts build
addition and subtraction, extend the calculator, expose and fix integer division, then add zero-divisor handling
after restart. The interruption case cancels while Freehand is waiting to start the command and checks for
replay on reopen. These cases do not exercise Claude Code inference.

With the explicit CLI path, the native test initializes the actual runtime and checks model and MCP discovery.
The other native cases use a [loopback service](../tests/claude_gateway.py) through Anthropic's documented
[gateway configuration][gateway]. They set an isolated home, generate a throwaway key and clear inherited
credentials. The mock handles only public Messages and token-counting requests and does not forward traffic.
It checks the synthetic key without retaining headers. The test expects nine inference requests, five commands,
the actual prompt, one tool, results paired by ID, and all prior prompts after resume. It separately interrupts
a partial response and a pending tool. Unexpected extra requests or different inventories fail the test.

**Evidence so far.** SDK 0.2.199 and Claude Code 2.1.346 completed native initialization. The runtime advertised
five model choices and the internal MCP server exposed only bash. The four-turn scenario passed with the scripted
peer. The native inference cases could not bind a loopback socket in the development sandbox. Native request counts,
continuation, resume and interruption remain unverified. A socket permission error is a test failure.

The test driver accepts only loopback configuration and checks the runtime's API-key source, default permission
mode and sandbox status. These checks do not prove that managed controls apply to Freehand's external shell.
No production shell authorization, real-account login, subscription route or billing fallback is enabled.

## Original feasibility study

### Who owns the next request?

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
The `claude_agent` setting constructs them all the same, and its tests are what say whether a Claude Code version
still reads them as written. It never rewrites a reasoning block: those go back exactly as the model sent them.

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

The hybrid experiment relaxes the original exact-import requirement. Registration still requires the native
calculator and interruption tests to pass, and an enforceable policy for external tool execution. Keep unsupported
history transitions disabled.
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
[gateway]: https://code.claude.com/docs/en/llm-gateway
[env]: https://code.claude.com/docs/en/env-vars
[i848]: https://github.com/anthropics/claude-agent-sdk-python/issues/848
[i980]: https://github.com/anthropics/claude-agent-sdk-python/issues/980
[i993]: https://github.com/anthropics/claude-agent-sdk-python/issues/993
[i1060]: https://github.com/anthropics/claude-agent-sdk-python/issues/1060
[t532]: https://github.com/anthropics/claude-agent-sdk-typescript/issues/532
