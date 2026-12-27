# Claude through Claude Code (`claude-agent`)

The `claude-agent` provider sends each model request through the official Claude Code runtime (the Claude Agent
SDK) instead of calling the Messages API itself. Freehand keeps the loop: Claude Code is started for one reply, is
handed Freehand's whole conversation, sends it to the model once, and exits. The tool calls of the reply come back
unexecuted and Freehand runs them, as with every other provider.

```json
{"provider": "claude-agent"}
```

Put that in `~/.freehand/config.json` (see [config.md](config.md)), or start one session with
`freehand --provider claude-agent`. It needs:

- an Anthropic API key, from `ANTHROPIC_API_KEY` or `freehand login anthropic`. **No Claude sign-in is read or
  offered**: see [Authentication](#authentication);
- the `claude` executable on `PATH`, or named by `FREEHAND_CLAUDE_CLI`, in a version the checks were run with:
  Claude Code 2.1.353, 2.1.354 or 2.1.358. Another version is not started until you approve that exact version
  ([Claude Code versions](#claude-code-versions));
- the Claude Agent SDK that has `single_inference()` in Freehand's own Python environment (3.10+). That function
  is not in a released SDK. A checkout of Freehand names the commit that has it and installs exactly that one:
  `uv sync --locked --group claude-agent` ([Installing it](#installing-it)).

`anthropic` stays the direct Messages API and is unchanged: it imports none of this. The two providers keep the
same transcript, so a session moves between them with nothing converted and nothing lost
([The provider and Freehand's surfaces](#the-provider-and-freehands-surfaces)).

The spelling this page used before, `{"provider": "anthropic", "claude_agent": true}`, still works: it is read as
`{"provider": "claude-agent"}` when a session starts. Settings files are not rewritten.

A second route has Claude Code answer with its own sign-in and no key. It is built and measured, and it is switched
off: see [Claude Code's own sign-in](#claude-codes-own-sign-in-built-measured-not-offered).

## Installing it

Three things decide what runs, and each is held to one version:

| What | Held by | To |
| --- | --- | --- |
| Freehand's Python packages, the SDK's own dependencies among them | `uv.lock` | one version of each, with its hashes |
| the Claude Agent SDK | `[tool.uv.sources]` in `pyproject.toml`, and `uv.lock` | one commit, named in full |
| Claude Code | `TESTED_CLAUDE_CODE_VERSIONS` in that SDK commit, asked of the executable before every call | 2.1.353, 2.1.354 or 2.1.358 |

From a checkout of Freehand:

```bash
uv sync --locked --group claude-agent                         # add --extra dev to run the tests
curl -fsSL https://claude.ai/install.sh | bash -s 2.1.358     # Anthropic's installer, for one version
claude --version                                              # 2.1.358 (Claude Code)
uv run --locked --group claude-agent freehand --provider claude-agent
```

- `--locked` stops if `uv.lock` does not match `pyproject.toml`, so nothing is resolved anew: one commit of
  Freehand gives one environment. The SDK is a dependency group (`claude-agent`), not an extra, and it is fetched
  only when the group is asked for: `uv sync --locked --extra dev`, which the other providers and CI use, neither
  installs nor fetches it. Name the group on `uv sync` each time; a sync without it removes the SDK again.
- The group is in a checkout only. The released package has no extra for this provider, on purpose: an extra
  cannot name a commit, so it would install the released SDK, and the provider refuses that one with a message
  that says what is missing. Without uv, `pip install "claude-agent-sdk @ git+<address>@<commit>"` with the two
  values from `pyproject.toml` gives the same SDK, but its dependencies are then whichever are newest.
- The installer command is the one [Anthropic documents][setup] for a specific version; it was not run for these
  measurements, where the executable came from Homebrew. Whatever installed it, Freehand asks the executable which
  version it is and starts nothing else ([Claude Code versions](#claude-code-versions)).
- Claude Code updates itself in the background unless it is told not to. The ones Freehand starts are told not to
  (`DISABLE_AUTOUPDATER=1`, a [documented variable][env], in the environment of every start). Your own use of
  `claude` is not Freehand's to configure: if it updates, Freehand refuses the new version until it is tested or
  approved. To keep the two apart, set `DISABLE_AUTOUPDATER` in Claude Code's own settings, or point
  `FREEHAND_CLAUDE_CLI` at a copy of the tested version.
- To move to another SDK commit: change `rev` in `pyproject.toml`, run `uv lock`, sync, and run the tests under
  [Tests](#tests). `tests/test_release_dependencies.py` holds the pin to a full commit that `uv.lock` repeats,
  keeps the SDK out of the released package's dependencies, and, in an environment installed from the lock, fails
  if that commit lacks anything the adapter asks of the SDK by name.

To work on the SDK and Freehand together, a checkout of the SDK beside this one takes the pinned one's place for
one command: `uv run --with-editable ../claude-agent-sdk-python freehand --provider claude-agent`.

## What stays Freehand's, and what Claude Code adds

| | With `claude-agent` |
| --- | --- |
| Loop, turn limit, retries | Freehand's. One model request for each of Freehand's model calls; Claude Code is told to retry nothing |
| Transcript | Freehand's `transcript.json`, edits included. For the length of one call the conversation is a session file in the configuration directory Claude Code is given; it is removed when the call ends, however it ends |
| Pictures the model views | The transcript keeps them as the model added them. In the request they are inside the tool result they came with, unchanged and in order, because of [the prompt cache](#the-prompt-cache). A picture the person sends stays in the person's message |
| Tools | Freehand's declarations and Freehand's execution, with its hooks. Claude Code has no tool of its own and runs none |
| System prompt | Freehand's, unchanged, as the third system block. Claude Code puts two blocks of its own before it: an attribution line and `You are a Claude agent, built on Anthropic's Claude Agent SDK.` |
| Tool names | Freehand's own: the model is offered `bash`, with Freehand's description and schema |
| Compaction | Freehand's. Claude Code's own is switched off; an over-long request comes back as the API's error and Freehand compacts |
| `max_output_tokens`, effort, `reasoning_summary` | Freehand's values reach the request |
| Other request fields | Claude Code's: `metadata`, its `anthropic-beta` values, where the cache marks go, `temperature: 1` when thinking is off |
| Stop | Claude Code is asked to stop, is confirmed gone, and is killed only if it does not leave; the adapter stays for the next call ([Stopping](#stopping-and-what-is-left-behind)) |
| Restart | Every call starts from the transcript, so a lost process or a new Freehand process loses nothing |
| Usage | The API's input, cache-read, cache-write and output tokens, priced by Freehand as for `anthropic` |

Not available with the provider, and refused with a message rather than dropped: `request_extra`, `gateway`,
`accounts`, `parallel_tool_calls: false`, an `auth` other than the API key, and `status_line: false` (Claude Code
adds a line of its own after tool results that no text follows; the status line is that text). The prompt-cache
keep-alive is off, because it would be a request of Freehand's beside the runtime.

A harness note that Freehand keeps as a `system` message goes to the model as user text: Claude Code takes no
mid-conversation system message. Claude Code does not turn thinking off for Opus 5.5, Sonnet 5.5, Haiku 5.5 and
the Fable models, whatever it is asked ([environment variables][env], `MAX_THINKING_TOKENS`).

This is not a model-only provider and should not be described as one. Three things keep it from that:
the two system blocks above, which no documented switch removes (the attribution block alone has one,
`CLAUDE_CODE_ATTRIBUTION_HEADER=0`, left at its default here); the import itself, which writes Claude Code's
transcript format, an internal format ([session storage][storage] documents store entries as opaque); and what
Claude Code does after a reply that was cut off, described below.

### Tool names

Tools declared through the SDK's in-process server reach the model as `mcp__<server>__<name>` unless
`CLAUDE_AGENT_SDK_MCP_NO_PREFIX=1` is set, which [the documentation][env] describes: "skip the `mcp__<server>__`
prefix on tool names from SDK-created MCP servers. Tools use their original names. SDK usage only". Both routes
now set it (`single_inference(prefix_tool_names=False)`), so the model reads `bash` in the tool list and in the
conversation, the name Freehand's prompt and transcript use.

The key route was moved to it after these checks against the executable, which are tests now: the request names
the tool `bash` and nothing else; a reply that calls `bash` comes back as Freehand's call; a reply that calls
`mcp__freehand__bash`, the name an earlier version offered, is answered `unknown tool` by Freehand and nothing
runs; a transcript written when the prefix was in use (the transcript itself always held `bash`; only call ids can
carry the old name) is continued unchanged. The prefix is still the SDK's default for other callers.

## How one call works

1. [`ClaudeAgent.send`](../src/freehand/runtime/providers.py) hands the call to
   [`ClaudeTurn`](../src/freehand/runtime/claude_turn.py). `ClaudeTurn.body` builds the request with
   `Anthropic.params`, so the messages, the tools and the prompt are the ones the direct provider would send.
   `ClaudeTurn.connection` decides who signs it, from the settings alone (`route()`).
2. A stdlib [`Bridge`](../src/freehand/runtime/claude_turn.py) passes it as one JSON line to
   `python -m freehand.claude_turn`, the [adapter](../src/freehand/claude_turn.py) that holds the SDK. It is the
   counterpart of [`copilot_bridge.py`](../src/freehand/copilot_bridge.py), which imports history with
   `history.import_conversation` and asks for one turn with `max_tool_turns=1`.
3. The adapter calls the SDK's `single_inference()`. It writes the conversation as transcript rows into a session
   file in the configuration directory Claude Code is given (`session_on_disk`; Freehand's own
   `~/.freehand/claude-agent` on the key route), with a record of that file in `~/.freehand/claude-agent-records`.
   Claude Code resumes it with `CLAUDE_CODE_RESUME_INTERRUPTED_TURN=1`, so it continues without a prompt.
   Freehand's tools are declared on an in-process MCP server whose handlers refuse to run; `max_turns=1`, a
   `PreToolUse` hook and a permission callback that both deny, and on the key route `--bare`.
   `CLAUDE_CODE_DISABLE_ATTACHMENTS=1` keeps Claude Code's running notes (tasks, changed files, skills, the token
   budget) out of the conversation in either mode.
4. The reply is read from the raw stream events. Anything that is not exactly one reply to this conversation is
   discarded with an error Freehand does not retry: a second model request, a tool that ran, a compaction, a
   sub-agent, tool calls that differ between the stream and Claude Code's parsed message, repeated ids, a usage
   report from Claude Code that counts more than the reply.
5. When the call returns or fails, Claude Code has exited and the session file and its record are gone.

The line protocol between the two processes: `{"operation": "call" | "models" | "stop", "id": n, ...}` one way;
stream events, `{"runtime": pid}`, and one of `{"result"}`, `{"error", "status"}` or `{"stopped": true}` the
other, each with the id.

### One request for each call

`max_turns=1` limits Claude Code's loop, not its requests. What bounds the requests, and what kind of assurance
each is:

| Claude Code would, by itself | What prevents it | Rests on | Measured |
| --- | --- | --- | --- |
| retry a failed request (10 times by default: 11 attempts for one 401) | `CLAUDE_CODE_MAX_RETRIES=0`; Freehand's own retry rules apply | a documented variable | 1 attempt for 400, 401, 500, 529; a dropped connection is retried by Freehand alone |
| summarize an over-long conversation in requests of its own and answer the summary | `DISABLE_AUTO_COMPACT=1`, `DISABLE_COMPACT=1` | documented variables | 1 request, the API's 400 returned; Freehand compacts |
| retry a 400 without thinking blocks or pre-release fields | `CLAUDE_CODE_DISABLE_REPLAYED_THINKING_PROBE=1`, `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` | documented variables | 1 request |
| fall back to a non-streaming request | `CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1` | a documented variable | 1 request |
| run a tool the model asked for, and send the result | no tool exists but Freehand's declarations; hook and permission callback deny; `max_turns=1` | documented options | 0 tools run, for one call and for several in one reply |
| ask the model to go on after `max_tokens`, a refusal or another unfinished end | a budget every reply exceeds (`max_budget_usd`), so Claude Code ends the run itself when the first request is answered | a documented option used for something it was not written for | 0 follow-up requests, each stop reason, with and without `--bare`, a model with and without a price, a key and a sign-in |
| the same, if the service reported no usage to charge | the adapter kills Claude Code when such a stop reason arrives | observed timing only: Claude Code starts the follow-up about 2 ms after the reply ends | 0 of 60 sent |
| make a request the stream does not show | Claude Code's own usage report (`modelUsage`) must name one model and no more tokens than the reply | a documented field, read after the fact | a counted second request fails the call |

What is a guarantee and what is not. The variables and options are documented, and each does what its
documentation says in every case tried. None of them is documented as "make exactly one model request": that
property is the sum of them plus the checks, and Claude Code offers no interface that promises it. The budget is
the nearest thing: [its documentation][cost] says the run stops "when the client-side cost estimate reaches this
USD value" and that the estimate "can pass this value", which is exactly the one request this needs. A count that
can be trusted without reservation comes only from the service's side, which is what the tests check, against a
scripted Messages API. A reply that ends unfinished is returned without its tool calls, and Freehand handles it
as it does for `anthropic`.

The same cases were run through Freehand as a whole, not only through the SDK (`tests/test_claude_turn.py`, the
official executable): replies that end in `max_tokens`, a refusal, `pause_turn`, `model_context_window_exceeded` and
`stop_sequence`; several tool calls in one reply; a reply whose stream is cut before it ends; a connection dropped
before any reply; an over-long prompt; stopping while a reply streams and while a command runs. In each, the
requests the scripted service received are Freehand's model calls and no others, and no command ran anywhere but in
Freehand.

### Stopping, and what is left behind

Stopping used to kill the adapter and Claude Code with it (`SIGKILL`), which gave nothing a chance to tidy up.
Now:

1. Freehand writes `{"operation": "stop"}` to the adapter. The adapter cancels the call.
2. The SDK sends Claude Code `SIGTERM`, which it answers by dropping the request and exiting (measured: about
   18 ms). It waits up to 2 seconds (`stop_timeout`), then kills it, and in either case waits until the process is
   gone.
3. The SDK removes the session file and its record. Only then does the adapter answer `{"stopped": true}`.
4. Freehand checks that the Claude Code process it was told about no longer exists. The adapter stays for the
   next call.
5. If the adapter says nothing within 10 seconds, or says `stopped` while Claude Code is still there, Freehand
   terminates the adapter's process group, kills it after 3 more seconds if need be, waits until the group is gone,
   and then removes what was left (next paragraph).

The same steps 2 and 3 run when a call fails or times out, when Freehand closes, and when the adapter is told to
terminate or loses its input because Freehand was killed: an adapter left alone stops Claude Code and tidies up
before it leaves.

What cannot tidy up is a process that is killed outright. For that there are the records: one small file per
session file, in `~/.freehand/claude-agent-records`, holding where the session file is and the size and SHA-256
of what was written, and locked by the operating system for as long as the call runs. Every adapter start, every
forced kill, and the start of every Freehand session, whichever provider it uses, looks for records nobody holds
and removes the session files they name, and only those (`remove_orphaned_sessions()` in the SDK;
`python -m freehand.claude_turn sweep` runs it once). A session on another provider looks only when a record is
there, in the background, and never fails or waits because of it; what was done is one line in its log:

- the record must be unlocked, which the operating system guarantees once the process that wrote it is gone;
- the file must be in a `projects/` folder, be named by the id in the record, and still begin with exactly the
  bytes that were written;
- nothing after those bytes may be a turn someone added. Claude Code appends bookkeeping rows of its own during a
  call; a person who resumed the session in Claude Code appends a `user` row. Such a file is theirs now. It is
  left where it is, its record is dropped, and Freehand's log says so.

A session file is removed whole or not touched; none is ever edited. A file without a record is never looked at,
so a session a person made in Claude Code cannot be removed: Freehand has no record of it. The project folder is
removed only if the call created it and it is empty. Tests hold each of these with the official executable: a
Freehand killed during a reply and the next Freehand removing its file; an orphan that was continued and is kept;
a person's own sessions in the same folder, before and after.

Three cases a killed process can leave that a record alone did not cover:

- **A Claude Code that outlived its call.** Killing Freehand's processes outright does not always end the Claude
  Code they started. Measured: a Claude Code whose host alone was killed went on with its request, and when the
  reply ended it wrote its session file again, after a sweep had removed it. So a call also notes which process
  its Claude Code is, in a file beside the record (`<session>.runtime`: the process id and the time that process
  started). The note is written when the process exists and before the handshake, because a resumed session sends
  its request before the handshake has returned (measured). A sweep that finds a note stops that process first,
  with `SIGTERM` and after 2 seconds `SIGKILL`, and removes the session file only once the process is gone. It
  signals a process only when the id and the start time both still match, so an id the system has since given to
  another program is never signalled. A Claude Code that cannot be stopped keeps its file and its record, the log
  says so, and the next sweep tries again.
- **Half a session file.** The file is written under another name (`<session>.jsonl.tmp`) and given its own name
  when it is complete. Claude Code is never started on half a conversation, a call killed while writing leaves
  nothing that Claude Code lists or resumes, and the sweep removes the half by the same record. A file that
  already has the session's name is never replaced or removed: the call fails instead.
- **The question about the sign-in.** `claude auth status` runs as a process of its own before a call on the
  sign-in route. A call that is stopped meanwhile ends that process, and one that has not answered after 30
  seconds is ended and nothing is sent.

What Freehand leaves alone: Claude Code keeps a registry of its own running processes in its configuration
directory (`sessions/<pid>.json`, with a `.key` file beside it under a sign-in). It removes them when it ends,
also when it is asked to stop. Measured: when Claude Code itself is killed outright they stay, and the next Claude
Code that starts removes them. They are Claude Code's bookkeeping and not Freehand's, so Freehand neither opens
nor removes them.

The process note needs a start time, which is read with `ps`. On Windows it is not read, so a sweep there removes
files and records as before and stops no process; the provider's tests with the executable run on macOS and Linux.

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
[says what that costs](#what-claude-code-still-adds-there).

How the user rows are cut decides whether Claude Code changes them. Tool results in a row of their own followed
by one row with all the text arrive as written. Text spread over two rows gets a newline added to the first. A
last row that holds results and text gets the newline and `Continue from where you left off.` after it. Results
with nothing after them get that line too. The SDK writes only the first layout and reports the last case.

Sessions and context, through Freehand as a whole:

| Case | Result |
| --- | --- |
| a long conversation (20 model calls, 20 commands, 10 signed thinking blocks) | every request holds the whole transcript, and each begins with the request before it, so the prompt cache has a stable prefix to read |
| stopping a reply, then going on | the next request begins with the one that was stopped |
| closing Freehand and reopening the session | the same; nothing of the conversation is kept anywhere but in the transcript |
| Freehand's compaction (an over-long prompt) | the summary requests and the request after them are Freehand's; the system blocks after the first are unchanged. The first, Claude Code's attribution line, carries a short mark that was the same throughout a conversation and different after the compaction, when the first message is a new one: the system prompt is then written to the cache again |
| an edited transcript | sent as edited |
| parallel tool calls after a signed thinking block | sent as written, signature included, results paired by id |
| two sessions at once in one working directory | separate adapters, separate session files, no request of one holds anything of the other |
| moving between `anthropic` and `claude-agent` | the transcript is used as it is, in both directions, with no conversion note |
| moving to and from another API (`openai-chat`) | converted exactly as it is for `anthropic` |

Five ways to get a model's next action out of Claude Code, for a model that wants two commands and then answers:

| Approach | Requests until the host has the action | Requests in all | Commands run by | Loop | History | Native tool calls |
| --- | --- | --- | --- | --- | --- | --- |
| one inference in a disposable runtime (this provider) | 1 | 2 | the host | host | host | yes, both |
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
not rename the tools the model is offered.

## Authentication

Claude Code is given the API key Freehand resolved, the address from `api_base`, and a configuration directory of
Freehand's own (`~/.freehand/claude-agent`). The adapter is started without any `ANTHROPIC_*` or `CLAUDE_*`
variable of the person's environment, and bare mode reads no OAuth sign-in and no keychain. The person's own
Claude Code settings, sessions, memory files and sign-in are neither read nor written, and a test holds that.

As Claude Code starts a call it says which credential it will use (`account` in its handshake). The adapter
checks it against the route: on this one it must be `ANTHROPIC_API_KEY` and no subscription, or Claude Code is
stopped at once and the call fails with an error Freehand does not retry. The handshake does not hold the request
back, so this stops a wrong bill early; it does not prevent the first bytes of one. What prevents it is the
environment the adapter is started with.

The provider bills the API key like `anthropic` does. Freehand offers no subscription route: the next section
says what exists, why it is off, and what would have to happen first.

Freehand's shell runs outside Claude Code. A sandbox or permission rule that an organization manages for Claude
Code does not govern it. Do not use the provider where such controls are required.

## Claude Code's own sign-in: built, measured, not offered

`{"provider": "claude-agent", "auth": "claude_code"}` has Claude Code answer with the sign-in it holds itself
(`claude auth login`), and Freehand gives it no key. **It is switched off.** With the setting alone, every request
is refused before anything is started, with a key at hand or without. It runs only for a person who also sets
`FREEHAND_CLAUDE_SIGN_IN=1` in their own environment. No interface offers it: the web interface and saved
connections refuse the value, `freehand login` takes no part in it, no command-line option names it, and
[config.md](config.md) does not list it. An `auth` that is neither the key nor `claude_code` is refused, and so are
settings that name both routes, so a misspelling cannot become the other route and a different bill. The older
spelling, `"claude_agent": "sign_in"` on the `anthropic` provider, is read as this one.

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

| | Key route (`auth` unset or `"api_key"`) | Sign-in route (`"claude_code"`, switched on) |
| --- | --- | --- |
| Credential | Freehand's key, as `ANTHROPIC_API_KEY` | none is given. Claude Code is started without any `ANTHROPIC_*`, `CLAUDE_*` or `AWS_BEARER_TOKEN_BEDROCK` variable of the person's environment, the name of their `CLAUDE_CONFIG_DIR` excepted, so its stored sign-in is the one credential it can find |
| Asked before sending | whether Freehand has a key | Claude Code itself, in the environment the call gets: [`claude auth status --json`][cli] must report `loggedIn`, `authMethod: "claude.ai"`, `apiProvider: "firstParty"` and a `subscriptionType`. A key, a helper script, a token in the environment or another provider sends nothing |
| Checked as the call starts | the handshake must name `ANTHROPIC_API_KEY` | the handshake must name a subscription at Anthropic's own service and no key or token, or Claude Code is stopped at once |
| Checked after | | the session must report `apiKeySource: "none"`, or the reply is discarded and not retried |
| Address | `api_base` | Anthropic's own. Any other `api_base` is refused: a sign-in is never sent to another address |
| Mode | `--bare` | not bare. `claude --help`: in bare mode "OAuth and keychain are never read" |
| Configuration directory | Freehand's own, `~/.freehand/claude-agent` | the person's own Claude Code's, where the sign-in is |
| Where the session file is during a call | in Freehand's directory | under `projects/` in theirs, readable by them alone, in the folder of the session's working directory |
| A 401 | Freehand's words about the key | "sign in again with `claude auth login`"; never a reason to use a key |
| Model list | Anthropic's API, with the key | what Claude Code's handshake names for the account, read without a model request |

The session file is not a detail. The SDK's store-backed resume builds Claude Code a temporary configuration
directory and copies the credentials into it, and when the environment names no key or token it reads the stored
sign-in to do that (`_internal/session_resume.py`: on macOS, from the Keychain). On this route nothing but the
unmodified executable may touch a sign-in, so `single_inference(session_on_disk=True)` writes the conversation
where Claude Code looks for sessions, has it resumed from there, and removes it. A contract test holds that no
configuration directory is built and no stored sign-in is read by the SDK.

Can the sign-in be checked before Claude Code sends the first model request? Whether one exists, and of which
kind: yes, by `claude auth status`, which is what is asked, in the environment the call then gets. Whether
Anthropic still accepts it: no documented interface says so without a request. `auth status` describes the sign-in
Claude Code holds, and whether it also asks Anthropic was not measured (that would take a revoked sign-in); the
handshake comes as the request starts and does not hold it back. So a sign-in that has expired or been revoked
may be found only by the first model request. That request then fails with a 401, which Freehand reports as
above, does not retry and never answers with a key.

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

So they last as long as the adapter does. They survive a stopped reply. They do not survive a restart of
Freehand: the first call afterwards has Claude Code say them again, at the end of the conversation as it then
is, and the requests after it keep them there. That is one rewrite of the cache from that point, once per
restart; a test holds the positions.

Pictures broke the prefix in another way, on Claude Code 2.1.358. After a last turn with loose pictures it adds a
line for each (`[Image: source: <session folder>/images/1.jpg]`), puts its one cache mark after them, and leaves them
out of the next request, so what was cached there is never read. The API looks for an earlier entry only 20 blocks
back, and a viewed picture was three blocks, so a call with several pictures had the whole conversation written
again. Freehand therefore puts the pictures the model views inside the tool result they came with: there Claude Code
adds nothing, and the request grows by a few blocks however many pictures there are. A picture the person sends is
left as it is, which can cost one rewrite of what came with it.

### The plan's limits and extra usage

The requests count against the plan's limits like Claude Code's own. Three questions, and what was found.

**Can Freehand see the plan's state?** Claude Code reports it on its stream after a reply (`rate_limit_event`:
status, window, reset time, whether extra usage is in use). But the budget that keeps a call to one request ends
the run before that report: measured with a real sign-in, the report came without the budget and did not come
with it. The one-request boundary matters more, so the budget stays, and the adapter asks another way: Claude
Code's `get_usage` control request, the structured form of its `/usage` command, sent beside the model request
(`single_inference(plan_usage=True)`). It is not a model request. It answers with how full each window is, when
each resets, and whether extra usage is enabled, and it answered during a budgeted call. The TypeScript SDK
declares it as experimental ("may change or be removed in any release without notice"), so this rests on an
interface that is declared and not promised: when Claude Code gives no answer, or another shape, Freehand knows
nothing of the plan, says nothing of it, and the call is otherwise as it was. Its answer can come from data Claude
Code had cached, so it can be minutes old.

**Can extra usage be prevented for one run?** No documented control does it. [Usage credits][costs] "let you keep
working past your plan's usage limit", and they are a setting of the account, changed with `/usage-credits` in
Claude Code or in the account's settings: no flag, variable or SDK option turns them off for a single process.
The reliable control is that setting. What Freehand does with what it can see:

- When the usage report shows a window used up **and** extra usage enabled, the next request is the one extra
  usage would pay for. Freehand refuses it before anything is started, says why and when the window resets, and
  does not try again. `FREEHAND_CLAUDE_EXTRA_USAGE=1` lets the person go on at that price.
- When Claude Code's stream does say a reply was billed as extra usage, Freehand logs it and stops in the same
  way.
- With extra usage off, a used-up window means the service refuses the request, which costs nothing. Freehand
  reports that as the plan's limit, with the window and its reset time when Claude Code gave them, and does not
  retry or use a key.

**Which limit counts which request?** A plan has limits for every model (the five-hour window and the week) and
limits for some. The usage report names `seven_day_opus` and `seven_day_sonnet`, and a list of limits by model
name (`model_scoped`; on the plan measured here, one row with a display name, a percentage and a reset time). A
limit for some models says nothing about a request to another, so each is applied only to the models it counts:

- the five-hour window and the week count every model;
- `seven_day_opus` counts a model whose identifier has the word `opus`, `seven_day_sonnet` one with `sonnet`;
- a limit from the list counts a model when every word and number of its display name is in the model's
  identifier, as often as the name has it: `Fable` counts `claude-fable-5-2`, and `Opus 5.5` counts
  `claude-opus-5-5` and not `claude-opus-5-0`;
- a name with nothing to compare, a limit with a name Freehand does not know, and extra usage itself count every
  model. In doubt a request is held, not sent;
- `seven_day_oauth_apps` and `seven_day_cowork` are in the report and are not acted on: nothing says they count
  these requests.

So with the Opus week used up and extra usage on, a request to an Opus model is refused before it is sent and a
request to Sonnet goes out. The stop after a reply billed as extra usage is tied to the limit and the model in
the same way: nothing more is sent that the same limit counts, and a model it does not count can go on. A refusal
by the service is reported as the plan's limit only when a limit that counts the model is full; beside a full
limit for other models it is an ordinary refusal. Whether extra usage is on is read from the usage report and
from the stream's own word for it (`overageEnabled`), whichever came.

What this cannot do: the state Freehand acts on is the one reported with the previous reply, so a limit that is
crossed by other use of the same account between two of Freehand's calls is seen one reply late, and that reply
can be billed as extra usage if the account allows it. The first call after Freehand starts is sent without any
knowledge of the plan. And none of the limit cases could be measured against the real service, because that would
take an account at its limit: the rules are tested with made-up reports only.

**What does Freehand show?** `/usage` shows the plan as Claude Code last reported it in this session, each field
only if it was given: for example `five-hour window 48% used, resets 2026-12-19 23:30 · week 19% used · extra
usage off`. A limit for some models is shown under the name Claude Code gives it (`Fable 40% used, resets …`).
Nothing is computed or filled in, and before the first reply there is nothing to show. The cost Freehand shows is
its estimate at API prices, marked `≈`, not a charge.

### Measured

Against the scripted Messages API (`tests/test_claude_turn.py`, the official executable, a wrapper that plays a
signed-in Claude Code by giving it a made-up bearer token and rewriting the credential its handshake names): each
of Freehand's model calls was one request; Freehand ran every command; the request held Freehand's prompt, tools
and conversation, plus Claude Code's one note, identical in every request of a session; a key in the person's
shell was in no request and no file; with no subscription sign-in reported, nothing was started; a call whose
handshake named a key was stopped, and a reply that a key turned out to have signed was discarded; stopping a
reply left their Claude Code directory as it was, their own sessions included; a Freehand that was killed left a
session file that the next one removed, and one that had been continued in Claude Code was kept; a Claude Code
that outlived a host killed alone was stopped by the next sweep before its file was removed; an executable of an
untested version was asked nothing but its version. The SDK's contract tests repeat the boundary cases in this
layout.

With a real sign-in, by hand, on 2026-12-19 (Claude Code 2.1.353, macOS, a Max plan, the unmodified executable):
24 model requests in all, 18 to Haiku 4.5 and 6 to Sonnet 5.5. No test sends one.

| Check | Result |
| --- | --- |
| requests counted by Claude Code's own request log, in the five calls made with it on | 1 each, of kind `sdk` |
| credential, as Claude Code recorded it | `apiKeySource: none`; route `anthropic` / `login`; the handshake named a subscription and no key or token |
| tools offered; tools run inside Claude Code | Freehand's one; none |
| `freehand -p` with the switch off | refused before anything started |
| `freehand -p` with the switch on, a task with two commands | 3 model calls, 2 commands run by Freehand, the file written |
| prompt tokens of those three calls: read from the cache / newly written | 798 / 872, then 1670 / 529, then 2199 / 171 |
| request fields for Sonnet 5.5, in a call with Freehand's settings that Claude Code logged | the `max_tokens` asked for (4096), `thinking: {"type": "adaptive"}`, the effort asked for, no `context_management`; Claude Code's `metadata` and beta values, `oauth-2025-04-20` among them |
| a reply cut off by `max_tokens`, with the budget, Claude Code's request log on | 1 request; the run ended `error_max_budget_usd` |
| the provider as it is now, a turn with one command (Haiku 4.5) | 2 model calls, the command run by Freehand, no session file, folder or record afterwards |
| the same, a reply stopped while it streamed | stopped 0.06 s after it was asked; Claude Code confirmed gone; the adapter kept; no session file, folder or record afterwards |
| through `freehand acp`, a turn with one command (Haiku 4.5) | `end_turn`; 2 model calls; the command run by Freehand in the client's folder; no sign-in method offered; no session file, folder or record afterwards |
| the same, `session/cancel` while a reply streamed | `cancelled` 0.18 s after it was asked; Claude Code confirmed gone; no session file, folder or record afterwards; `freehand acp` left with status 0 when its input ended |
| the model list, from the handshake alone | four models with their effort levels; no model request |
| plan state on the stream | with the budget: none (2 calls); without it: `allowed`, window `five_hour`, extra usage `rejected` |
| plan state from the usage request, during a budgeted call | both windows as percentages with reset times; extra usage not enabled |
| the usage request by itself, with no model request | the same, and the limits for some models: `seven_day_opus` and `seven_day_sonnet` empty, one row in `model_scoped` |
| the person's Claude Code directory afterwards | no session file, no new project folder, prompt history unchanged |
| the account's email address in Freehand's files | in none |

Each call read from the cache everything the call before it had sent: the prefix holds.

What this rests on that is not documented: the transcript format, as on the key route; the rows in which Claude
Code records what it has said; and the usage request, which is declared experimental. All are pinned by tests
against the executable, not by an interface.

## The provider and Freehand's surfaces

`claude-agent` is a provider of its own (`providers.ClaudeAgent`), not a mode of `anthropic`. It shares the
Anthropic provider's transcript format, prompt, tool declarations and prices, and differs in how a request reaches
the model. What the split looks like, with the [Copilot provider](copilot.md) as the reference:

| | Where it lives | Copilot's counterpart |
| --- | --- | --- |
| Identity | `providers.PROVIDERS["claude-agent"]`; `--provider claude-agent`; `"provider"` in settings | `providers.PROVIDERS["copilot"]` |
| Transcript format | `providers.format_of(name)`: Anthropic Messages, shared with `anthropic` | Chat Completions, shared with `openai-chat` |
| Authentication | the `auth` setting, resolved by `claude_turn.route()`: `api_key` (default) or `claude_code`; `agent.credentials()` holds no secret for the second | the runtime's own GitHub sign-in |
| Models | `freehand models`, `/model`, `freehand check`: Anthropic's API with a key; Claude Code's own list with its sign-in (`claude_turn.models()`). Nothing is listed that neither named | `client.list_models()` |
| Reasoning | Freehand's effort and summary settings, as for `anthropic`; the sign-in's model list carries each model's effort levels | sent only to models whose capabilities support it |
| Usage | the API's token counts per reply; cost at API prices, marked `≈` under a plan; the plan's state as Claude Code reported it, in `/usage` | the SDK's token counts; no bill |
| Session capabilities | resume, edit, compaction, provider switch: all Freehand's, from the transcript | the same |
| Older settings | `providers.migrated()`: `anthropic` + `claude_agent` becomes this provider when a session starts; files are left as written | |

Surface by surface:

| Surface | State |
| --- | --- |
| Command line | `--provider claude-agent` and settings; `freehand models` and `freehand check` list models by the route; `freehand login anthropic` is the key. No option names the sign-in |
| Terminal interface | the service is named `Anthropic API (Claude Code)` or `Claude Code sign-in`, and the credential as it is for other providers; `/usage` adds the plan line; `/model` lists by the route. `/provider` offers `Claude Code sign-in` only when `FREEHAND_CLAUDE_SIGN_IN=1` is set, moves that one session to it, and saves nothing: the settings and the saved connections never name the sign-in |
| Web interface | the provider is among those a connection can name, with a key ("Anthropic Messages via Claude Code (official SDK, API key)"). The sign-in cannot be chosen or saved there; settings written by hand for it are shown, with no credential listed |
| Desktop | no provider code of its own: it shows the web interface. The packaged runtime (`desktop/scripts/bundle-cli.sh`) bundles neither the Agent SDK nor Claude Code, so the provider can work there only when the backend's Python environment has the SDK and `claude` is installed, and otherwise the first request says what is missing. Not tried in a packaged build |
| ACP | sessions are created from the same settings, so a default of `claude-agent` applies; ACP itself has no provider or model choice and offers no sign-in: see [ACP](#acp) |
| Provider switching | `anthropic` to and from `claude-agent`: the transcript as it is. To and from other APIs: converted as for `anthropic`, with Freehand's usual note |
| Session resume | from the transcript; the provider is the session's own setting |
| Usage and limits | see the table above; nothing is shown that Claude Code or the API did not report |

### ACP

`freehand acp` needs nothing of its own for this provider: a session takes the person's settings, the turn is the
same `Agent` turn, and the updates an ACP client gets are Freehand's. Checked through `freehand acp` itself over
its standard input and output, with the official executable and the scripted API:

- a turn with a streamed reply and a command: the text arrives as chunks, the command is announced and run by
  Freehand in the client's folder, the turn ends `end_turn`, each model call is one request with Freehand's prompt
  and one tool, and nothing is left in Claude Code's directory;
- `session/load` in another `freehand acp` process, and a prompt after it: the next request carries the earlier
  turn from Freehand's transcript;
- `session/cancel` during a reply: the turn ends `cancelled`, Claude Code is gone, the adapter stays, the stopped
  reply is in no later request, and the next prompt in the same session is answered;
- a client that goes away during a reply: `freehand acp` leaves, and Claude Code and the adapter with it;
- an untested Claude Code version: the prompt fails and nothing is sent; with the person's approval in the
  environment `freehand acp` was started in, it runs;
- the sign-in route: `initialize` offers no authentication method and no ACP method names the route; the person's
  settings name it, or the command line's `--auth claude_code` (on `freehand acp`, and on `freehand` itself for an
  interactive or `-p` run). With the switch off the prompt is refused before Claude Code is asked anything: it runs
  only when `FREEHAND_CLAUDE_SIGN_IN=1` is in the environment Freehand was started in.

One thing a client does not get: ACP answers a refused or failed turn with a general error, for every provider
(`Authentication required` when the credentials are not usable, which is also the answer while the sign-in switch
is off; `The Freehand turn failed or reached a usage limit` otherwise). Why, for instance which Claude Code version
was found and how to approve it, is in the session's own `log/harness.log`.

Where it differs from the Copilot integration:

| | Copilot SDK | Claude Agent SDK (`claude-agent`) |
| --- | --- | --- |
| How one turn is asked for | documented, experimental SDK calls: import history into an empty session, `max_tool_turns=1` | no such call exists: a session file in Claude Code's own format, resumed, bounded by `max_turns=1`, a budget and checks |
| System prompt | replaced by Freehand's (`system_message` mode `replace`) | Freehand's, after two blocks of Claude Code's |
| Context added by the runtime | the request is the runtime's to build, and was not measured here | key route: none. Sign-in route: one note with the working directory, the model, the date and the account's email address |
| One request per turn | not guaranteed: the runtime can summarize a long history by itself | held by documented switches plus checks, and verified against a scripted service; not promised by any interface |
| Tools | declarations only, no handlers | declarations only; handlers, a hook and a permission callback that refuse |
| Tool names | Freehand's | Freehand's (`CLAUDE_AGENT_SDK_MCP_NO_PREFIX`) |
| Signed reasoning | not kept across turns | kept and sent back, signatures included |
| Prompt caching | the runtime's | Anthropic's, with a stable prefix; rewritten once after a restart on the sign-in route |
| Sign-in | offered: `freehand login copilot`, through the official runtime | not offered. Key route: an API key. Sign-in route: built, off, pending Anthropic's answer |
| May a third-party application use the subscription? | yes, through the Copilot SDK | not without Anthropic's approval |
| Credentials | the runtime's, in a directory of Freehand's | key route: Freehand's key. Sign-in route: Claude Code's own store, which Freehand never reads |
| Stop | the SDK session is aborted and deleted | Claude Code is asked to stop, confirmed gone, killed as a fallback; orphaned session files, and a Claude Code left running, are found by Freehand's own records |
| Limits and extra cost | the subscription's allowances apply; not shown | the plan's limits, each applied to the models it counts, and whether extra usage is on, as Claude Code reports them; an extra-usage request is refused before it is sent, as far as the report allows |
| Runtime version | the SDK pins its runtime | the person's own `claude`; three versions recorded as tested, any other refused until the person approves that exact version |
| Packaging | an optional extra (`freehand-ai[copilot]`) | a dependency group of a checkout, pinned to one commit of the SDK branch; not in the released package |

## Claude Code versions

What this provider relies on is partly observed behaviour, so it is tied to the versions it was observed with.
`TESTED_CLAUDE_CODE_VERSIONS` in the SDK names them: `("2.1.353", "2.1.354", "2.1.358")`. The measurements in this document were made with 2.1.353;
both contract suites ([Tests](#tests)) passed again with 2.1.354 on 2026-12-22 and with 2.1.358 on 2026-12-24.

A version that is not among them is not started. Before each call, and before Claude Code is asked how it is
signed in, the adapter asks the executable which version it is (`claude --version`: no session, no request,
about 13 ms). The question has to come first, because a resumed session sends its request before the handshake
that names the version has returned (measured): a check of the handshake alone would be too late. When the
version is another one, or the executable does not say, nothing is started and the person reads:

> Claude Code 2.1.999 is not a version Freehand's one-request checks have been run against (2.1.353, 2.1.354, 2.1.358), so it was
> not started and nothing was sent. To use it all the same, set FREEHAND_CLAUDE_UNTESTED_VERSION=2.1.999: that
> approves this one version, and the next one is asked about again.

The approval is the person's, for one version, written out: `FREEHAND_CLAUDE_UNTESTED_VERSION=2.1.999`. It is not
a switch. `1`, `yes`, `*`, a prefix, a range and a list are refused and nothing is sent, so an approval cannot
outlast the version it was given for: after Claude Code's next update the refusal is back. No setting, option or
interface gives the approval; only that variable does. Under an approved version every reply is checked as
before, and the session's log says once for that version that it is used on approval and not on the checks.

The handshake is still checked, as the second of two (`single_inference(accepted_versions=...)` in the SDK): a
Claude Code that names another version there than its `--version` did is stopped at once and no reply of it is
used. By then its request may have left, so this one is a stop and not a prevention. An SDK that cannot hold
Claude Code to a version is not used at all.

Every reply still carries the version of the Claude Code that answered.

To add a version: install it, run the SDK's contract tests and Freehand's against it (the two commands with
`CLAUDE_AGENT_SDK_TEST_CLI` and `FREEHAND_TEST_CLAUDE_CLI` under [Tests](#tests)), and add it to the tuple when
they pass. One of the contract tests fails with exactly that instruction when the installed version is not in the
tuple. The tests are the contract: they would show a Claude Code that retries, compacts, continues an unfinished
reply, prefixes tool names, changes the transcript rows it writes, stops answering the usage request, or ignores
`SIGTERM`.

## Requirements against the evidence

| Requirement | Result | Why |
| --- | --- | --- |
| System prompt ownership | partly | Freehand's prompt is exact, after two blocks of Claude Code's |
| Conversation source of truth | passed | the transcript is the only copy; every request equals it, block for block |
| Agent loop ownership | passed | request counts equal Freehand's model calls in every test |
| Tool execution | passed | no tool ran in Claude Code; unknown and built-in tool names are answered by Freehand |
| Tool names | passed | Freehand's own on both routes, by a documented variable |
| Permissions and hooks | partly | Freehand's apply; Claude Code's managed controls do not reach Freehand's shell |
| Structured history import | passed for text, images, tool calls and results, signed thinking | through an internal format; not for a `system` message in the conversation or a tail of bare tool results |
| Inference boundaries | passed in every case tried; not guaranteed by an interface | documented switches, a documented budget and after-the-fact checks; see [One request for each call](#one-request-for-each-call) |
| Stopping and cleanup | passed on macOS and Linux | graceful stop with a bounded wait, confirmation, forced fallback, and recovery by Freehand's own records of what a killed process left: its session file, half of one, and a Claude Code still running |
| Session recovery | passed | lost adapter, stop during a reply, stop during a command, new process, killed process |
| Native tool execution | passed | none is authorized and none happens |
| Subscription authentication | feasible; not authorized for an application | built behind a switch that is off, see above. With it, system prompt ownership is as here, and conversation ownership is partial: Claude Code adds its note |
| Extra usage | cannot be prevented by a per-run control | refused before sending when Claude Code's usage report shows it would apply to the model asked for; the account's own setting is the control |
| Compatibility across Claude Code versions | two versions recorded | another is not started without the person's approval of that exact version; the tests are the contract to run on an upgrade |
| Installation | pinned in a checkout | `uv.lock`, one commit of the SDK, one Claude Code version; not in the released package |
| ACP | passed | through `freehand acp` itself: a turn, reload, cancel, a client that leaves, an untested version, the sign-in switch |
| The live API | checked by hand on the sign-in route only | 24 requests, see above; no test sends a request to a billed API, and the key route has never sent one |

## What is in the SDK, and what is in Freehand

In the SDK branch, because they need its transport, its session handling and its control protocol, and none of
them knows anything about Freehand:

- `single_inference()` and its errors (`_internal/single_inference.py`): one reply for a host that owns the loop.
  Its switches, the budget, the stop sequence (`stop_timeout`), the callbacks `on_process` and `on_account`, the
  check of Claude Code's usage report, `plan_usage`, and the versions: `TESTED_CLAUDE_CODE_VERSIONS`,
  `claude_code_version()`, `accepted_versions` and `ClaudeCodeVersionError`. The SDK knows which versions its own
  checks were run against and can hold a call to a list; whose approval adds to the list is the host's affair;
- `conversation_to_session_entries()`, `import_conversation_to_store()` and `validate_conversation()`
  (`_internal/conversation_import.py`), and `splice_announcements()` for what Claude Code said;
- `session_records` and `remove_orphaned_sessions()` (`_internal/session_records.py`): the record of a session
  file, the note of the Claude Code process that reads it, and the rule for removing one, which stops that process
  first. For the note to exist before the request does, `ClaudeSDKClient` tells `single_inference()` when its
  transport is connected (one private attribute in `client.py`, unset for every other caller);
- the `tool_aliases` option (`types.py`, sent in `initialize`).

They use what the SDK already had: `--resume`, `--max-turns`, extra flags, the control protocol. Nothing in Claude
Code itself is changed, and a method added to the wrapper adds no feature to the runtime: every behaviour above is
the unmodified executable's.

The branch is backwards compatible: everything is an addition, every new argument of `single_inference()` has a
default that leaves a call as it was, and the SDK's own tests pass unchanged. Two things a caller of an earlier
`single_inference()` would notice: a reply's `result_subtype` is now `error_max_budget_usd` where it was `success`
or `error_max_turns` (the budget ends the run), and a `max_budget_usd` of the caller's own is refused, since the
call sets it.

In Freehand: the provider and its settings, the migration of the older spelling, the request, the key and
address, the retry rules, the stream display, the two processes and their protocol
([`runtime/claude_turn.py`](../src/freehand/runtime/claude_turn.py), stdlib only), and the adapter
([`claude_turn.py`](../src/freehand/claude_turn.py)): which credential each route must show, the question put to
`claude auth status`, the memory that holds Claude Code's announcements, what is kept of the plan's state, where
the records are, which limit counts which model, how a person approves a version, and the tidying when a session
starts. And everything a person reads: the refusals, the plan's limit, the extra-usage stop.

What upstream would have to add for this to stop depending on internals: a documented history import
([#848][i848]), a documented single-inference mode that never continues an unfinished reply, a documented way to
hand the whole context to the host that still reads a sign-in, and a stable form of the usage request.
[OpenCode's provider][opencode] made the other choice: Claude Code runs the loop there.

## Tests

```bash
uv run pytest -q tests/test_claude_turn.py tests/test_claude_agent_provider.py   # 234 tests; 50 more skip
uv sync --locked --extra dev --group claude-agent                                # the pinned SDK
FREEHAND_TEST_CLAUDE_CLI="$(command -v claude)" uv run --locked --extra dev --group claude-agent \
  pytest -q tests/test_claude_turn.py tests/test_claude_agent_provider.py        # 284, with the executable
uv run --locked --extra dev --group claude-agent pytest -q tests/test_release_dependencies.py   # the pins
```

With a checkout of the SDK beside this one, `uv run --with-editable ../claude-agent-sdk-python pytest ...` runs
the same tests against that checkout instead of the pinned commit.

The second form drives the unmodified executable against a [scripted Messages API](../tests/fake_providers.py)
on this machine with a synthetic key. It checks, for every request the service receives: the prompt, the tools,
the conversation block for block, the model, `max_tokens`, and that no text of Claude Code's own was sent. The
cases cover parallel calls, tool names Freehand does not have (the old prefixed one among them), every way a
reply can end, a cut stream and a dropped connection, retries, an overflow compacted by Freehand, an edited
transcript, a long conversation, two sessions at once, a lost adapter and a new process, stopping during a reply
and during a command, an adapter that does not answer or lies about having stopped, a Freehand that is killed and
the next one tidying up after it on whichever provider it uses, moving between providers, usage, a Claude Code of
an untested version with and without the person's approval, `freehand acp` end to end ([ACP](#acp)), and the
person's own Claude Code being left alone.

The sign-in route is tested the same way and never with a sign-in. Offline: the switch, the refusals, that no key
reaches the adapter, each answer `claude auth status` can give, what the handshake must name, the `apiKeySource`
check, the announcements, the plan's limit, which limit counts which model, and the extra-usage rules. With the
executable: a wrapper answers `auth status` as a signed-in Claude Code would and starts the official executable
with a made-up bearer token for the scripted API, which is what a sign-in is to the runtime.

`tests/test_claude_agent_provider.py` holds the provider's surfaces: the command line, the interface's words,
model listing by route, connections and the web interface's refusal of the sign-in.

The SDK branch has its own tests, in its checkout:

```bash
uv run pytest -q                                              # the whole suite, offline
CLAUDE_AGENT_SDK_TEST_CLI="$(command -v claude)" uv run pytest -q tests/test_single_inference_runtime.py
uv run ruff check src tests && uv run mypy src/
```

## Earlier prototype: hybrid session

This prototype predates the provider above and is kept as it was. Nothing registers it: there is no login, model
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
The `claude-agent` provider constructs them all the same, and its tests are what say whether a Claude Code version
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
[cost]: https://code.claude.com/docs/en/agent-sdk/cost-tracking
[costs]: https://code.claude.com/docs/en/costs
[setup]: https://code.claude.com/docs/en/setup
[i848]: https://github.com/anthropics/claude-agent-sdk-python/issues/848
[i980]: https://github.com/anthropics/claude-agent-sdk-python/issues/980
[i993]: https://github.com/anthropics/claude-agent-sdk-python/issues/993
[i1060]: https://github.com/anthropics/claude-agent-sdk-python/issues/1060
[t532]: https://github.com/anthropics/claude-agent-sdk-typescript/issues/532
