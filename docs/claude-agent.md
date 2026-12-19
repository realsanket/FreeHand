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

A second route has Claude Code answer with its own sign-in and no key. It is built and measured, and it is switched
off: see [Claude Code's own sign-in](#claude-codes-own-sign-in-built-measured-not-offered).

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
the two system blocks above, which no documented switch removes (the attribution block alone has one,
`CLAUDE_CODE_ATTRIBUTION_HEADER=0`, left at its default here); the import itself, which writes Claude Code's
transcript format, an internal format ([session storage][storage] documents store entries as opaque); and the end
of a reply that was cut off, described below. The tool-name prefix does have a documented switch,
`CLAUDE_AGENT_SDK_MCP_NO_PREFIX=1` ([environment variables][env]): with it the model is offered `bash`. The
sign-in route uses it. This route has not been moved to it, so that what it sends is what was measured.

## How one call works

1. [`Anthropic.send`](../src/freehand/runtime/providers.py) (line 1526) hands the call to
   [`ClaudeTurn`](../src/freehand/runtime/claude_turn.py) when the setting is on. `ClaudeTurn.body` (line 196)
   builds the request with `Anthropic.params`, so the messages, the tools and the prompt are the ones the direct
   provider would send. `ClaudeTurn.connection` (line 219) decides who signs it.
2. A stdlib [`Bridge`](../src/freehand/runtime/claude_turn.py) (line 74) passes it as one JSON line to
   `python -m freehand.claude_turn`, the [adapter](../src/freehand/claude_turn.py) that holds the SDK. It is the
   counterpart of [`copilot_bridge.py`](../src/freehand/copilot_bridge.py), which imports history with
   `history.import_conversation` (line 199) and asks for one turn with `max_tool_turns=1` (line 208).
3. The adapter calls the SDK's `single_inference()`. It writes the conversation as transcript rows into an
   in-memory session store, resumes that session with `CLAUDE_CODE_RESUME_INTERRUPTED_TURN=1` so that Claude Code
   continues without a prompt, declares Freehand's tools on an in-process MCP server whose handlers refuse to
   run, and sets `max_turns=1`, a `PreToolUse` hook and a permission callback that both deny, `--bare` and
   `--no-session-persistence`. `CLAUDE_CODE_DISABLE_ATTACHMENTS=1` keeps Claude Code's running notes (tasks,
   changed files, skills, the token budget) out of the conversation in either mode.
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

Without `--bare` each case was still one request, but Claude Code added notes of its own to the conversation
(its working directory and platform, the model's name, the date, and at that time its token budget). That is why
bare mode is not a choice on this route. The sign-in route cannot use it, and
[says what that costs](#what-claude-code-still-adds-there). In both modes Claude Code left no file in its
configuration directory.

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

This setting bills the API key like `anthropic` does. Freehand offers no subscription route: the next section
says what exists, why it is off, and what would have to happen first.

Freehand's shell runs outside Claude Code. A sandbox or permission rule that an organization manages for Claude
Code does not govern it. Do not use the setting where such controls are required.

## Claude Code's own sign-in: built, measured, not offered

`"claude_agent": "sign_in"` has Claude Code answer with the sign-in it holds itself (`claude auth login`), and
Freehand gives it no key. **It is switched off.** With the setting alone, every request is refused before
anything is started, with a key at hand or without. It runs only for a person who also sets
`FREEHAND_CLAUDE_SIGN_IN=1` in their own environment. No interface offers it, `freehand login` takes no part in
it, and [config.md](config.md) does not list the value. A value that is neither `true` nor `"sign_in"` is refused
too, so a misspelling cannot become the key route and a different bill.

The switch is a statement, not a lock: anyone who reads this page can set it. Whether a published Freehand may
contain the route at all is a question for Anthropic, and it is open ([#349][issue]).

### Why it is off

Anthropic's [terms][legal], as read on 2026-12-19:

> **OAuth authentication** is intended exclusively for purchasers of Claude Free, Pro, Max, Ultra, Team, and
> Enterprise subscription plans and is designed to support ordinary use of Claude Code and other native Anthropic
> applications.
>
> **Developers** building products or services that interact with Claude's capabilities, including those using
> the Agent SDK, should use API key authentication through Claude Console or a supported cloud provider. Anthropic
> does not permit third-party developers to offer Claude.ai login into their own applications, or to route
> requests through Free, Pro, Max, or Ultra plan credentials on behalf of their users. Moreover, developers may
> not collect, store, or intermediate Claude.ai credentials or session tokens — sign-in to a Claude account must
> complete through Anthropic's own flow.

The same page says that this does not "prevent an end user from signing in to the unmodified Claude Code binary
with their own Claude subscription", that the plans' limits "assume ordinary, individual usage of Claude Code and
the Agent SDK", that the binary "must not be modified" and that no "authentication method built into it" may be
removed, disabled or restricted, and that Anthropic "may do so without prior notice" when it enforces any of
this. The [SDK overview][overview] has the short form: "Unless previously approved, Anthropic does not allow
third party developers to offer claude.ai login or rate limits for their products, including agents built on the
Claude Agent SDK."

How we read that, which is not legal advice. What is built here keeps on the right side of the last sentence of
the quotation: Freehand collects, stores and passes on no credential, and signing in happens in Claude Code
alone. But a Freehand that shipped this route would be an application that routes its users' requests through
their plan credentials, which the sentence before it does not permit without approval. One person running it for
themselves under their own sign-in is closer to the individual use of the Agent SDK that the plans assume;
whether Anthropic counts it as ordinary use is Anthropic's to say. Hence the switch, and hence this stays out of
everything Freehand offers until Anthropic has answered in writing.

### How it differs from the key route

| | Key route (`true`) | Sign-in route (`"sign_in"`, switched on) |
| --- | --- | --- |
| Credential | Freehand's key, as `ANTHROPIC_API_KEY` | none is given. Claude Code is started without any `ANTHROPIC_*`, `CLAUDE_*` or `AWS_BEARER_TOKEN_BEDROCK` variable of the person's environment, the name of their `CLAUDE_CONFIG_DIR` excepted, so its stored sign-in is the one credential it can find |
| Asked before sending | whether Freehand has a key | Claude Code itself: [`claude auth status --json`][cli] must report `loggedIn`, `authMethod: "claude.ai"`, `apiProvider: "firstParty"` and a `subscriptionType`. A key, a helper script, a token in the environment or another provider sends nothing |
| Checked after | | the session must report `apiKeySource: "none"`, or the reply is discarded and not retried |
| Address | `api_base` | Anthropic's own. Any other `api_base` is refused: a sign-in is never sent to another address |
| Mode | `--bare` | not bare. `claude --help`: in bare mode "OAuth and keychain are never read" |
| Configuration directory | Freehand's own, `~/.freehand/claude-agent` | the person's own Claude Code's, where the sign-in is |
| How the conversation gets there | an in-memory session store | a session file under `projects/` in that directory, for the length of the call |
| Tool names | `mcp__freehand__bash` | `bash` |
| A 401 | Freehand's words about the key | "sign in again with `claude auth login`"; never a reason to use a key |

The session file is not a detail. The SDK's store-backed resume builds Claude Code a temporary configuration
directory and copies the credentials into it, and when the environment names no key or token it reads the stored
sign-in to do that (`_internal/session_resume.py`, line 376: on macOS, from the Keychain). On this route nothing
but the unmodified executable may touch a sign-in, so `single_inference(session_on_disk=True)` writes the
conversation where Claude Code looks for sessions, has it resumed from there, and removes it. A contract test
holds that no configuration directory is built and no stored sign-in is read by the SDK.

### What documented configuration turns off

Everything of the person's own Claude Code but the sign-in, each by a documented option or variable, and none of
them disturbs the sign-in:

| Ambient thing | Turned off by |
| --- | --- |
| user, project and local settings files: hooks, permission rules, `env`, `apiKeyHelper`, plugins, output style | `setting_sources=[]` |
| `CLAUDE.md` files and rules | `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1` |
| auto memory | `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` |
| skills, slash commands | `skills=[]` |
| built-in tools, deferred tool loading | `tools=[]`, `ENABLE_TOOL_SEARCH=false` |
| MCP servers of the user and the project, claude.ai connectors | `strict_mcp_config`, `ENABLE_CLAUDEAI_MCP_SERVERS=false` |
| built-in subagents | `CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS=1` (and there is no tool to start one) |
| notes about tasks, changed files, skills and the token budget | `CLAUDE_CODE_DISABLE_ATTACHMENTS=1` |
| compaction, prompt suggestions, the session-title request, other background traffic | `DISABLE_AUTO_COMPACT`, `DISABLE_COMPACT`, `CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false`, `CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` |

Measured with all of these present in the configuration directory and the project at once (memory files at both
levels, hooks on four events at both levels, a skill, a command, an agent, an MCP server at both levels, an output
style): nothing of them was in the request, no hook ran, no server was started, and the session reported one tool,
Freehand's. Settings an organization manages are not turned off, and are not meant to be.

### What Claude Code still adds there

Outside bare mode Claude Code tells the model about its surroundings, in the conversation
("Claude Code delivers them in the conversation, not the system prompt"), and no documented switch stops it:

- the working directory, whether it is a git repository, the platform, the shell and the OS version;
- the model's name, id and knowledge cutoff;
- today's date;
- with a sign-in, **the account's email address**, with a line asking the model to use it only to identify the
  user.

To Sonnet 5.5 the first three go as one `system` message after the user turn that was last at the time, and the
email as a `<system-reminder>` block in a user message. To Haiku 4.5 all four are `<system-reminder>` blocks, put
inside the last tool result when the turn ended with one. `--safe-mode`, `--restricted`,
`CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT`, `--exclude-dynamic-system-prompt-sections`, `--system-prompt-snapshot off`
and `CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS` were each tried and remove none of them. Sending the turn over stdin
with `verbatim_prompts` instead of resuming it removes none either, and costs an invented assistant turn.

This is the boundary that keeps the strict architecture out of reach with a sign-in. The documented way to hand
the whole context to the host is bare mode, and bare mode reads no sign-in. So on this route the model is told
four things that Freehand did not write and that its transcript does not hold. The working directory is at least
true: Claude Code is started in the session's own.

The system prompt is the same as on the key route: Freehand's, exact, after the same two blocks.

### The prompt cache

Claude Code says those things once per session. Every call here is a new session, so left alone they would move
to the newest message on each call, the message before it would read differently from one request to the next,
and nothing after the system prompt could be read from the prompt cache. Measured: so it is.

Claude Code records what it has said as rows in the session file. `single_inference(announcements=...)` reads
them back after a call and writes them into the next call's file where they were, so Claude Code finds them said
already. They are used only while the conversation still begins the same way (a digest of it is kept with them);
after an edit or a compaction they are dropped and Claude Code says them again. The adapter keeps them in memory
and nowhere else, because of the email address: nothing of them is in the transcript, the call trace or a log.

### Measured

Against the scripted Messages API (`tests/test_claude_turn.py`, the official executable, a wrapper that plays a
signed-in Claude Code by giving it a made-up bearer token): each of Freehand's model calls was one request;
Freehand ran every command; the request held Freehand's prompt, tools and conversation, plus the one `system`
message, identical in every request of a session; a key in the person's shell was in no request and no file; with
no subscription sign-in reported, nothing was started; a reply that a key turned out to have signed was discarded.
The SDK's contract tests repeat the boundary cases in this layout: an API error is one attempt (401, 500), a reply
cut off by `max_tokens` or a refusal is not continued, an over-long prompt is the API's error and not a summary,
a cancelled call leaves no session behind. Outside bare mode the `PreToolUse` hook runs as well, so a tool call
is refused by one more layer than on the key route.

With a real sign-in, by hand, on 2026-12-19 (Claude Code 2.1.353, macOS, a Max plan, the unmodified executable):
ten requests in all, four to Haiku 4.5 and six to Sonnet 5.5. No test sends one.

| Check | Result |
| --- | --- |
| requests counted by Claude Code's own request log, in the five calls made with it on | 1 each, of kind `sdk` |
| credential, as Claude Code recorded it | `apiKeySource: none`; route `anthropic` / `login` |
| tools offered; tools run inside Claude Code | Freehand's one; none |
| `freehand -p` with the switch off | refused before anything started |
| `freehand -p` with the switch on, a task with two commands | 3 model calls, 2 commands run by Freehand, the file written |
| prompt tokens of those three calls: read from the cache / newly written | 798 / 872, then 1670 / 529, then 2199 / 171 |
| request fields for Sonnet 5.5, in a call with Freehand's settings that Claude Code logged | the `max_tokens` asked for (4096), `thinking: {"type": "adaptive"}`, the effort asked for, no `context_management`; Claude Code's `metadata` and beta values, `oauth-2025-04-20` among them |
| plan state on the stream | `allowed`, window `five_hour`, extra usage `rejected` |
| the person's Claude Code directory afterwards | no session file, no new project folder, prompt history unchanged |
| the account's email address in Freehand's files | in none |

Each call read from the cache everything the call before it had sent: the prefix holds.

### Usage, and what is left behind

The requests count against the plan's limits like Claude Code's own. Claude Code reports the plan's state with
each call; when it says a reply was billed as extra usage beyond the plan, Freehand logs that, and does not stop
what the account's own setting allows. The cost Freehand shows is its estimate at API prices, not a charge.

During a call the conversation is a file in the person's Claude Code directory, readable by them alone, in the
folder of the session's working directory. It is removed when the call ends, fails or is stopped. A Freehand
that is killed outright leaves it, and Claude Code will then list it as a session of that project. Claude Code
also keeps its own bookkeeping there (`.claude.json`), as it does for any run.

What this rests on that is not documented: the transcript format, as on the key route, and now also the rows in
which Claude Code records what it has said. Both are pinned by tests against the executable, not by an interface.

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
| Subscription authentication | feasible; not authorized for an application | built behind a switch that is off, see above. With it, system prompt ownership is as here, and conversation ownership is partial: Claude Code adds its notes |
| Compatibility across Claude Code versions | unverified | one version checked; the tests are the contract to run on an upgrade |
| The live API | checked by hand on the sign-in route only | ten requests, see above; no test sends a request to a billed API, and the key route has never sent one |

## What is in the SDK, and what is in Freehand

In the SDK branch, because they need its transport, its session store and its control protocol:
`single_inference()` and its errors (`_internal/single_inference.py`, the switches at line 125, the function at
line 470), `conversation_to_session_entries()`, `import_conversation_to_store()` and `validate_conversation()`
(`_internal/conversation_import.py`, the row layout at line 71), and the `tool_aliases` option (`types.py` line
2852, sent in `initialize` at `_internal/query.py` line 615). They use what the SDK already had: the store-backed
resume (`_internal/session_resume.py` line 142) and `--resume`, `--max-turns` and extra flags
(`_internal/transport/subprocess_cli.py` lines 882, 825, 989). Nothing in Claude Code itself is changed, and a
method added to the wrapper adds no feature to the runtime: every behavior above is the unmodified executable's.

Added there for the sign-in route, each an argument of `single_inference()` that changes nothing when left out:
`session_on_disk` (the session file, `_write_session` at line 347), `announcements` (what Claude Code said, carried
between calls: `splice_announcements` at line 172 of `conversation_import.py`) and `prefix_tool_names`; and on the
reply, `init` (what Claude Code reported about the session, `apiKeySource` included), `rate_limits` and
`announcements`. `CLAUDE_CODE_DISABLE_ATTACHMENTS=1` joined the switches every call sets. The SDK knows nothing
about who may use a sign-in: it only stops handling credentials when told to.

In Freehand: the setting, the request, the key and address, the retry rules, the stream display, the process
handling; and for the sign-in route the switch, the refusals, the question put to `claude auth status`, the check
of `apiKeySource`, and the memory that holds Claude Code's announcements
([`claude_turn.py`](../src/freehand/claude_turn.py), lines 106 to 170). What upstream would have to add for this
to stop depending on internals: a documented history import ([#848][i848]), a documented single-inference mode
that never continues a cut-off reply, and a documented way to hand the whole context to the host that still reads
a sign-in. [OpenCode's provider][opencode] made the other choice: Claude Code runs the loop there.

## Tests

```bash
uv run pytest -q tests/test_claude_turn.py                     # 66 tests, need nothing else
FREEHAND_TEST_CLAUDE_CLI="$(command -v claude)" uv run --with-editable ../claude-agent-sdk-python \
  pytest -q tests/test_claude_turn.py                          # 85, with the official executable
```

The second form drives the unmodified executable against a [scripted Messages API](../tests/fake_providers.py)
on this machine with a synthetic key. It checks, for every request the service receives: the prompt, the tools,
the conversation block for block, the model, `max_tokens`, and that no text of Claude Code's own was sent. The
cases cover parallel calls, tool names Freehand does not have, a cut-off reply and a refusal, retries, an
overflow compacted by Freehand, an edited transcript, a lost adapter and a new process, stopping during a reply
and during a command, moving between the direct provider and this one, usage, and the person's own Claude Code
being left alone. The SDK branch has its own contract tests (`tests/test_single_inference_runtime.py`).

The sign-in route is tested the same way and never with a sign-in. Offline: the switch, the refusals, that no key
reaches the adapter, each answer `claude auth status` can give, the `apiKeySource` check, the announcements.
With the executable: a wrapper answers `auth status` as a signed-in Claude Code would and starts the official
executable with a made-up bearer token for the scripted API, which is what a sign-in is to the runtime.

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
[cli]: https://code.claude.com/docs/en/cli-reference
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
