"""One-reply adapter for the official Claude Agent SDK, isolated from the Python 3.9 agent runtime.

No tool runs here. Each request hands Freehand's whole conversation to a fresh Claude Code process, which sends it to
the model once. The reply's tool calls go back to Freehand unexecuted, and the process is gone when the call returns.
The counterpart of copilot_bridge.py; see docs/claude-agent.md.

One JSON object per line each way. From Freehand: {"operation": "call", "id": n, ...}, {"operation": "stop",
"id": n}, {"operation": "models", "id": n, ...}. Back, all with the id: stream events, {"runtime": pid} when Claude
Code has started, then one of {"result": ...}, {"error": ..., "status": ...} or, for a call that was stopped,
{"stopped": true} once Claude Code has exited and its session file is gone. The input is read while a call runs, so a
stop arrives; when it ends (Freehand is gone) or this process is told to terminate, the call in flight is stopped the
same way before the process leaves. `python -m freehand.claude_turn sweep` removes what an adapter that was killed
left behind, and exits.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any, Callable

from freehand.runtime.claude_turn import INSTALL, UNTESTED_SWITCH, ClaudeTurnError, records_dir

SERVER = "freehand"            # names the in-process server that declares Freehand's tools; not part of their names
STATUS_TIMEOUT = 30.0     # seconds `claude auth status` gets to answer
STOP_TIMEOUT = 2.0             # seconds Claude Code gets to leave by itself when a call is stopped, before it is killed
EFFORTS = ("low", "medium", "high", "xhigh", "max")
NO_CLI = ("The claude executable was not found. Install Claude Code, or name the executable with "
          "FREEHAND_CLAUDE_CLI.")
# Claude Code is started once for each reply. None of those starts may fetch a newer executable in the background:
# the version that answers stays the one the person installed and Freehand asked for (`accepted`).
NO_UPDATE = {"DISABLE_AUTOUPDATER": "1"}
# The sign-in route (auth "claude_code"). Claude Code runs in the person's own configuration directory, which is
# where its sign-in is, so everything else it would take from there or from their account is switched off by name.
# Settings files, memory files, skills, hooks and MCP servers are already off for every call (single_inference()).
SIGN_IN_ENV = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS": "1",
               "ENABLE_CLAUDEAI_MCP_SERVERS": "false", "CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION": "false",
               "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
               **NO_UPDATE}
NO_STATUS = "Claude Code did not say how it is signed in (`claude auth status --json`). Nothing was sent."
NOT_SIGNED_IN = ("Claude Code is not signed in with a Claude subscription (it reports the sign-in method {method!r} "
                 "at {provider!r}). Sign in with `claude auth login`, which Freehand takes no part in. Nothing was "
                 "sent, and no API key is used in its place.")
NOT_THE_SIGN_IN = ("Claude Code signed this request with {source!r}, not with its sign-in; the reply was discarded.")
# From Claude Code's own start-up message, which comes as it begins the request: stopped at once, not tried again.
WRONG_SIGN_IN = ("Claude Code would sign this request with {source!r}, not with its sign-in; it was stopped. No API "
                 "key is used in its place.")
NOT_THE_KEY = ("Claude Code would sign this request with {source!r} and not with the API key Freehand gave it; it "
               "was stopped.")
OLD_SDK = ("This needs a newer Claude Agent SDK than the one installed: its single_inference() has to keep session "
           "records (session_records) and accept only named Claude Code versions (accepted_versions). See "
           "docs/claude-agent.md.")
# Freehand's one-request checks are partly what a version was seen to do, so a version they were not run against
# sends nothing until the person approves that very version.
UNTESTED = ("Claude Code {version} is not a version Freehand's one-request checks have been run against ({tested}), "
            "so it was not started and nothing was sent. To use it all the same, set " + UNTESTED_SWITCH
            + "={version}: that approves this one version, and the next one is asked about again. See "
            "docs/claude-agent.md.")
NO_VERSION = ("The claude executable did not say which version it is (`claude --version`), so it was not started "
              "and nothing was sent. Freehand's one-request checks have been run against {tested}.")
OTHER_VERSION = ("Claude Code said as it started that it is version {version}, which is neither a version Freehand's "
                 "one-request checks have been run against ({tested}) nor the one approved. It was stopped, and no "
                 "reply of it is used.")
TOLD = 8                       # how many of Claude Code's announcements are kept; a conversation seldom has over two


def relay(emit: Callable[[dict], Any]) -> Callable[[dict], None]:
    """Pass the reply's stream on in the Responses event names Freehand's display understands."""
    kinds: dict[int, str] = {}

    def on(event: dict) -> None:
        kind = event.get("type")
        if kind == "content_block_start":
            kinds[event["index"]] = (event.get("content_block") or {}).get("type", "")
            if kinds[event["index"]] == "thinking":
                emit({"event": "response.reasoning_summary_part.added", "data": {}})
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta":
                emit({"event": "response.output_text.delta", "data": {"delta": delta.get("text", "")}})
            elif delta.get("type") == "thinking_delta":
                emit({"event": "response.reasoning_summary_text.delta", "data": {"delta": delta.get("thinking", "")}})
        elif kind == "content_block_stop":
            thought = kinds.get(event["index"]) == "thinking"
            emit({"event": "response.reasoning_summary_part.done" if thought else "response.output_item.done",
                  "data": {}})
        elif kind == "message_stop":
            emit({"event": "response.completed", "data": {}})
    return on


def options(sdk: Any, request: dict) -> Any:
    cli = os.environ.get("FREEHAND_CLAUDE_CLI") or shutil.which("claude")
    if not cli:
        raise ClaudeTurnError(NO_CLI)
    workdir = request.get("workdir")
    thinking = request.get("thinking") or {}
    adaptive = thinking.get("type") == "adaptive"
    summarized = adaptive and thinking.get("display") == "summarized"
    effort = request.get("effort")
    if request.get("sign_in"):
        # No key, no address and no token: this process was started without any (adapter_env), so the sign-in Claude
        # Code holds is the one credential it can find. Freehand never reads, copies or stores it.
        env = {**SIGN_IN_ENV, "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(int(request["max_tokens"]))}
        if request.get("claude_config_dir"):
            env["CLAUDE_CONFIG_DIR"] = request["claude_config_dir"]
    else:
        # The key and the address are Freehand's, and so is the configuration directory: nothing of the person's own
        # Claude Code (settings, sessions, sign-in) is read or written. Only model requests leave the machine.
        env = {"ANTHROPIC_API_KEY": request["key"], "CLAUDE_CONFIG_DIR": request["config_dir"],
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", **NO_UPDATE,
               "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(int(request["max_tokens"]))}
        if request.get("api_base"):
            env["ANTHROPIC_BASE_URL"] = request["api_base"]
    if not summarized:
        # Without its pre-release fields Claude Code sends the thinking setting as Freehand wrote it and no
        # context_management of its own. A summarized display is one of those fields, so it needs them on.
        env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
    return sdk.ClaudeAgentOptions(
        cli_path=cli, cwd=workdir if workdir and os.path.isdir(workdir) else os.getcwd(),
        model=request.get("model"), system_prompt=request.get("system"),
        # Freehand sends no thinking field to the models that predate adaptive thinking; left unset, Claude Code
        # would turn a fixed budget on for them by itself.
        thinking=({"type": "adaptive", "display": "summarized"} if summarized else {"type": "adaptive"}) if adaptive
        else {"type": "disabled"},
        effort=effort if adaptive and effort in EFFORTS else None, env=env,
        # Bare mode: no hooks, memory files or environment reminders, and an API key is the only sign-in it reads.
        # Which is why the sign-in route cannot use it.
        extra_args={} if request.get("sign_in") else {"bare": None})


async def signed_in(cli: str, env: dict) -> None:
    """Have Claude Code say which credential it would use, in the environment the call gets, before anything is sent.
    Only a Claude subscription sign-in at Anthropic's own service passes: a key, a token, a helper script or another
    provider would be a different bill."""
    status = None
    try:
        asked = await asyncio.create_subprocess_exec(
            cli, "auth", "status", "--json", env={**os.environ, **env}, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        asked = None
    if asked is not None:
        try:
            said, _ = await asyncio.wait_for(asked.communicate(), STATUS_TIMEOUT)
            status = json.loads(said.decode("utf-8", "replace"))
        except (OSError, ValueError, asyncio.TimeoutError):
            status = None
        finally:
            # A call that is stopped here leaves no Claude Code behind it either: this one is ended with the call.
            if asked.returncode is None:
                with contextlib.suppress(OSError):
                    asked.kill()
                with contextlib.suppress(OSError):
                    await asyncio.shield(asked.wait())
    if not isinstance(status, dict):
        raise ClaudeTurnError(NO_STATUS)
    if not (status.get("loggedIn") is True and status.get("authMethod") == "claude.ai"
            and status.get("apiProvider") == "firstParty" and status.get("subscriptionType")):
        # The answer also names the account; only the kind of sign-in is repeated.
        raise ClaudeTurnError(NOT_SIGNED_IN.format(method=str(status.get("authMethod")),
                                                   provider=str(status.get("apiProvider"))))


async def accepted(sdk: Any, made: Any, request: dict) -> tuple:
    """The Claude Code versions that may answer: the ones the SDK's checks were run against, and the one the person
    approved. The executable is asked which it is before anything else of a call, its sign-in included: another
    version, or none, is not started at all."""
    if not hasattr(sdk, "claude_code_version") or (
            "accepted_versions" not in inspect.signature(sdk.single_inference).parameters):
        raise ClaudeTurnError(OLD_SDK)
    tested = tuple(sdk.TESTED_CLAUDE_CODE_VERSIONS)
    approved = request.get("approved_version")
    versions = tested + ((approved,) if isinstance(approved, str) and approved else ())
    installed = await sdk.claude_code_version(made.cli_path, made.env)
    if installed not in versions:
        raise ClaudeTurnError((UNTESTED if installed else NO_VERSION).format(version=installed,
                                                                             tested=", ".join(tested)))
    return versions


def remember(told: list, announcements: Any) -> None:
    """Keep what Claude Code told the model about its surroundings, for the next call of the same conversation."""
    new = list(announcements or [])
    names = [(item["after"], item["digest"]) for item in new]
    told[:] = ([item for item in told if (item["after"], item["digest"]) not in names] + new)[-TOLD:]


def credential(sdk: Any, request: dict) -> Callable[[dict], None]:
    """What Claude Code's handshake must say about the credential it will use, for the route the request names. It
    comes as Claude Code starts the request, not before it: a wrong one is stopped at once, not prevented."""
    def check(account: dict) -> None:
        key, token = account.get("apiKeySource"), account.get("tokenSource")
        named = [str(source) for source in (key, token) if source not in (None, "none")]
        if request.get("sign_in"):
            if named or not account.get("subscriptionType") or account.get("apiProvider") != "firstParty":
                # A status Freehand does not retry: the same Claude Code would answer the same way.
                raise ClaudeTurnError(WRONG_SIGN_IN.format(source=(named or ["no subscription sign-in"])[0]))
        elif account and (key != "ANTHROPIC_API_KEY" or account.get("subscriptionType")):
            raise ClaudeTurnError(NOT_THE_KEY.format(source=str(key or "a subscription sign-in")))
    return check


WINDOWS = ("five_hour", "seven_day", "seven_day_opus", "seven_day_sonnet")


def used_of(window: Any) -> dict | None:
    """How full one window of the usage report is and when it resets, when it says how full: to a tenth of a percent
    when Claude Code says so (utilization_precise), else its whole percent."""
    used = None
    if isinstance(window, dict):
        precise = window.get("utilization_precise")
        used = precise if isinstance(precise, (int, float)) and not isinstance(precise, bool) else window.get("utilization")
    if not isinstance(used, (int, float)) or isinstance(used, bool):
        return None
    resets = window.get("resets_at")
    return {"used": used, **({"resets": resets} if isinstance(resets, str) else {})}


def plan_of(limits: Any, usage: Any = None) -> dict:
    """What Claude Code said of the plan during a call, without the fields Freehand has no use for: the newest limit
    state from its stream, and from its usage report how full each window is, how full each limit it keeps for one
    model is, and whether extra usage is on. Numbers, times, yes or no and the names of models only; nothing of it
    names the account. Windows it keeps for other products (`seven_day_oauth_apps`, `seven_day_cowork`) are left
    out: nothing says they count a request made this way."""
    last = (limits or [{}])[-1]
    out = {k: last[k] for k in ("status", "rateLimitType", "resetsAt", "utilization", "overageStatus",
                                "overageResetsAt", "overageDisabledReason", "isUsingOverage", "overageInUse",
                                "overageEnabled", "surpassedThreshold") if last.get(k) is not None}
    report = usage.get("rate_limits") if isinstance(usage, dict) else None
    if isinstance(report, dict):
        windows = {name: used_of(report.get(name)) for name in WINDOWS}
        windows = {name: window for name, window in windows.items() if window}
        if windows:
            out["windows"] = windows
        # A limit for one model, under the name Claude Code shows for it ("Fable"): which model that is, is for
        # the runtime to compare with the request's model.
        rows = report.get("model_scoped") if isinstance(report.get("model_scoped"), list) else []
        models = [{"name": " ".join(row["display_name"].split())[:40], **used_of(row)} for row in rows
                  if isinstance(row, dict) and isinstance(row.get("display_name"), str)
                  and row["display_name"].strip() and used_of(row)]
        if models:
            out["models"] = models
        extra = report.get("extra_usage")
        if isinstance(extra, dict) and isinstance(extra.get("is_enabled"), bool):
            out["extraUsageEnabled"] = extra["is_enabled"]
    return out


async def call(sdk: Any, request: dict, emit: Callable[[dict], Any], told: Any = None) -> dict:
    tools = [sdk.HostTool(t["name"], t["description"], t["input_schema"]) for t in request.get("tools") or []]
    made = options(sdk, request)
    if "session_records" not in inspect.signature(sdk.single_inference).parameters:
        raise ClaudeTurnError(OLD_SDK)
    # The conversation goes to Claude Code as a session file in its configuration directory for the length of the
    # call, with a record of it in Freehand's own folder: a file that outlives a killed adapter is found again by
    # that record and removed. The tools keep Freehand's names (CLAUDE_AGENT_SDK_MCP_NO_PREFIX).
    how: dict = {"session_on_disk": True, "prefix_tool_names": False, "session_records": records_dir(),
                 "stop_timeout": STOP_TIMEOUT, "on_account": credential(sdk, request),
                 "on_process": lambda pid: emit({"runtime": pid}),
                 # Compared again with what Claude Code says as it starts: the executable may have been replaced.
                 "accepted_versions": await accepted(sdk, made, request)}
    if request.get("sign_in"):
        await signed_in(made.cli_path, made.env)
        # The other way to hand the conversation over has the SDK build Claude Code a directory and copy its
        # credentials there, reading the stored sign-in to do so. Claude Code's notes about its surroundings are
        # given back to it so that it says them once (they hold the account's email address, so they stay in this
        # process's memory and go nowhere else).
        told = [] if told is None else told
        how["announcements"] = tuple(told)
        # The one-request budget ends Claude Code's run before it reports the plan's state on the stream, so it is
        # asked for that state beside the request. Not a model request; an SDK without the question reports nothing.
        if "plan_usage" in inspect.signature(sdk.single_inference).parameters:
            how["plan_usage"] = True
    try:
        reply = await sdk.single_inference(request["messages"], tools=tools, options=made,
                                           server_name=SERVER, on_stream_event=relay(emit), **how)
    except sdk.ClaudeCodeVersionError as exc:
        tested = ", ".join(sdk.TESTED_CLAUDE_CODE_VERSIONS)
        said = OTHER_VERSION if exc.started else UNTESTED if exc.version else NO_VERSION
        raise ClaudeTurnError(said.format(version=exc.version, tested=tested)) from None
    except sdk.InferenceBoundaryError as exc:
        # A status Freehand does not retry: a tool may have run, or the reply may answer another request.
        raise ClaudeTurnError(f"Claude Code went beyond one model request; its reply was discarded ({exc}).") from None
    except sdk.SingleInferenceError as exc:
        # No status means no answer from the service at all, which Freehand may try again.
        error = ClaudeTurnError(str(exc), exc.status or 0)
        error.plan = plan_of(getattr(exc, "rate_limits", None), getattr(exc, "plan_usage", None))
        raise error from None
    except ValueError as exc:
        raise ClaudeTurnError(f"Claude Code cannot be given this conversation unchanged: {exc}") from None
    if reply.appended_text is not None:
        raise ClaudeTurnError("Claude Code added text of its own to the conversation; the reply was discarded.")
    out = {"content": reply.content, "stop_reason": reply.stop_reason, "usage": reply.usage, "model": reply.model,
           "ended": reply.result_subtype, "runtime_version": reply.claude_code_version,
           "runtime_tested": reply.claude_code_version in sdk.TESTED_CLAUDE_CODE_VERSIONS}
    if request.get("sign_in"):
        source = reply.init.get("apiKeySource")
        if source != "none":
            raise ClaudeTurnError(NOT_THE_SIGN_IN.format(source=str(source)))
        remember(told, reply.announcements)
        plan = plan_of(reply.rate_limits, getattr(reply, "plan_usage", None))
        if plan:
            out["plan"] = plan
    return out


async def models(sdk: Any, request: dict) -> dict:
    """The models Claude Code itself offers the account it is signed in with: its handshake, and no model request."""
    made = options(sdk, {**request, "model": None, "system": "", "max_tokens": 1})
    versions = await accepted(sdk, made, request)
    if request.get("sign_in"):
        await signed_in(made.cli_path, made.env)
    made.tools, made.skills, made.setting_sources, made.strict_mcp_config = [], [], [], True
    made.extra_args = {**made.extra_args, "no-session-persistence": None}
    seen: dict = {}
    async with sdk.ClaudeSDKClient(options=made) as client:
        seen = await client.get_server_info() or {}
    if seen.get("claude_code_version") not in versions:
        raise ClaudeTurnError(OTHER_VERSION.format(version=seen.get("claude_code_version"),
                                                   tested=", ".join(sdk.TESTED_CLAUDE_CODE_VERSIONS)))
    credential(sdk, request)(dict(seen.get("account") or {}))
    listed = []
    for model in seen.get("models") or []:
        name = model.get("resolvedModel")
        if isinstance(name, str) and name and name not in [m["id"] for m in listed]:
            listed.append({"id": name, "efforts": list(model.get("supportedEffortLevels") or []),
                           "adaptive_thinking": bool(model.get("supportsAdaptiveThinking")),
                           "thinking_off": bool(model.get("supportsThinkingOff"))})
    return {"models": listed, "runtime_version": seen.get("claude_code_version")}


def sweep(sdk: Any) -> list:
    """Remove the session files an adapter that was killed left in Claude Code's directory: the ones Freehand's own
    records name, when no running call holds the record and the file is still what was written."""
    if not hasattr(sdk, "remove_orphaned_sessions"):
        return []
    return [entry for entry in sdk.remove_orphaned_sessions(records_dir()) if entry.get("session")]


GENERIC = ("The Claude Agent SDK could not complete this request. Check the claude executable, the address and the "
           "key; see docs/claude-agent.md.")


async def answer(sdk: Any, request: dict, emit: Callable[[dict], Any], told: list) -> None:
    number = request.get("id")

    def send(message: dict) -> None:
        emit({"id": number, **message})
    try:
        if sdk is None or not hasattr(sdk, "single_inference"):
            raise ClaudeTurnError(INSTALL)
        if request.get("operation") == "call":
            send({"result": await call(sdk, request, send, told)})
        elif request.get("operation") == "models":
            send({"result": await models(sdk, request)})
        else:
            raise ClaudeTurnError("Unknown Claude Code adapter operation.")
    except ClaudeTurnError as exc:
        send({"error": str(exc), "status": exc.status, **({"plan": exc.plan} if getattr(exc, "plan", None) else {})})
    except Exception:
        # The SDK's own message may quote the request or the service; say only what the person can act on.
        send({"error": GENERIC, "status": 400})


async def serve(emit: Callable[[dict], Any]) -> None:
    try:
        import claude_agent_sdk as sdk
    except ImportError:
        sdk = None
    loop = asyncio.get_running_loop()
    lines: asyncio.Queue = asyncio.Queue()

    def read() -> None:
        # Its own thread: the input stays read while a call runs, which is how a stop gets through.
        with contextlib.suppress(OSError, ValueError):
            for line in sys.stdin:
                loop.call_soon_threadsafe(lines.put_nowait, line)
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(lines.put_nowait, None)
    threading.Thread(target=read, name="freehand-claude-input", daemon=True).start()
    with contextlib.suppress(NotImplementedError, ValueError, RuntimeError):     # Windows; not the main thread
        loop.add_signal_handler(signal.SIGTERM, lines.put_nowait, None)   # told to leave: as if the input ended
    if sdk is not None:
        swept = await asyncio.to_thread(sweep, sdk)
        if swept:
            emit({"swept": swept})
    told: list = []
    running: Any = None
    number: Any = None
    while (line := await lines.get()) is not None:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("not an object")
        except ValueError:
            emit({"error": "The Claude Code adapter was sent an invalid request.", "status": 400})
            continue
        if request.get("operation") == "stop":
            if running is not None and not running.done() and request.get("id") == number:
                running.cancel()                      # it answers {"stopped": true} itself, when all is tidy
            else:
                emit({"id": request.get("id"), "stopped": True})      # nothing of that call is running
        elif running is not None and not running.done():
            emit({"id": request.get("id"), "error": "The Claude Code adapter is still answering another call.",
                  "status": 400})
        else:
            number = request.get("id")
            running = asyncio.create_task(answer(sdk, request, emit, told))

            def ended(task: Any, number: Any = number) -> None:
                # Said when the call has ended, however early it was stopped: the SDK has stopped Claude Code and
                # removed the session file by then, or the call never got as far as starting it.
                if task.cancelled():
                    emit({"id": number, "stopped": True})
            running.add_done_callback(ended)
    if running is not None and not running.done():
        running.cancel()
        with contextlib.suppress(BaseException):
            await running


def main() -> None:
    output = sys.stdout
    lock = threading.Lock()
    # SDK diagnostics must not share the protocol stream.
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        def emit(message: dict) -> None:
            # Freehand may be gone already; tidying up goes on without anyone to tell.
            with lock, contextlib.suppress(OSError, ValueError):
                output.write(json.dumps(message) + "\n")
                output.flush()
        if sys.argv[1:] == ["sweep"]:
            try:
                import claude_agent_sdk as sdk
                emit({"swept": sweep(sdk)})
            except ImportError:
                emit({"swept": []})
            return
        asyncio.run(serve(emit))


if __name__ == "__main__":
    main()
