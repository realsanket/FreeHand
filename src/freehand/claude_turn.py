"""One-reply adapter for the official Claude Agent SDK, isolated from the Python 3.9 agent runtime.

No tool runs here. Each request hands Freehand's whole conversation to a fresh Claude Code process, which sends it to
the model once. The reply's tool calls go back to Freehand unexecuted, and the process is gone when the call returns.
The counterpart of copilot_bridge.py; see docs/claude-agent.md.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import shutil
import subprocess
import sys
from typing import Any, Callable

from freehand.runtime.claude_turn import INSTALL, ClaudeTurnError

SERVER = "freehand"            # the model is offered Freehand's tools as mcp__freehand__<name>
EFFORTS = ("low", "medium", "high", "xhigh", "max")
NO_CLI = ("The claude executable was not found. Install Claude Code, or name the executable with "
          "FREEHAND_CLAUDE_CLI.")
# The sign-in route (claude_agent "sign_in"). Claude Code runs in the person's own configuration directory, which is
# where its sign-in is, so everything else it would take from there or from their account is switched off by name.
# Settings files, memory files, skills, hooks and MCP servers are already off for every call (single_inference()).
SIGN_IN_ENV = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS": "1",
               "ENABLE_CLAUDEAI_MCP_SERVERS": "false", "CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION": "false",
               "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
NO_STATUS = "Claude Code did not say how it is signed in (`claude auth status --json`). Nothing was sent."
NOT_SIGNED_IN = ("Claude Code is not signed in with a Claude subscription (it reports the sign-in method {method!r} "
                 "at {provider!r}). Sign in with `claude auth login`, which Freehand takes no part in. Nothing was "
                 "sent, and no API key is used in its place.")
NOT_THE_SIGN_IN = ("Claude Code signed this request with {source!r}, not with its sign-in; the reply was discarded.")
OLD_SDK = ("The sign-in route needs the Claude Agent SDK whose single_inference() takes session_on_disk: see "
           "docs/claude-agent.md.")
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
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
               "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(int(request["max_tokens"]))}
        if request.get("api_base"):
            env["ANTHROPIC_BASE_URL"] = request["api_base"]
    if not summarized:
        # Without its pre-release fields Claude Code sends the thinking setting as Freehand wrote it and no
        # context_management of its own. A summarized display is one of those fields, so it needs them on.
        env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
    return sdk.ClaudeAgentOptions(
        cli_path=cli, cwd=workdir if workdir and os.path.isdir(workdir) else os.getcwd(),
        model=request["model"], system_prompt=request["system"],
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
    def ask() -> Any:
        return subprocess.run([cli, "auth", "status", "--json"], env={**os.environ, **env}, capture_output=True,
                              text=True, timeout=30, stdin=subprocess.DEVNULL)
    try:
        status = json.loads((await asyncio.to_thread(ask)).stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        status = None
    if not isinstance(status, dict):
        raise ClaudeTurnError(NO_STATUS)
    if not (status.get("loggedIn") is True and status.get("authMethod") == "claude.ai"
            and status.get("apiProvider") == "firstParty" and status.get("subscriptionType")):
        # The answer also names the account; only the kind of sign-in is repeated.
        raise ClaudeTurnError(NOT_SIGNED_IN.format(method=str(status.get("authMethod")),
                                                   provider=str(status.get("apiProvider"))))


def remember(told: list, announcements: Any) -> None:
    """Keep what Claude Code told the model about its surroundings, for the next call of the same conversation."""
    new = list(announcements or [])
    names = [(item["after"], item["digest"]) for item in new]
    told[:] = ([item for item in told if (item["after"], item["digest"]) not in names] + new)[-TOLD:]


async def call(sdk: Any, request: dict, emit: Callable[[dict], Any], told: Any = None) -> dict:
    tools = [sdk.HostTool(t["name"], t["description"], t["input_schema"]) for t in request.get("tools") or []]
    made = options(sdk, request)
    how: dict = {}
    if request.get("sign_in"):
        if "session_on_disk" not in inspect.signature(sdk.single_inference).parameters:
            raise ClaudeTurnError(OLD_SDK)
        await signed_in(made.cli_path, made.env)
        # The conversation goes to Claude Code as a session file in its own directory for the length of the call: the
        # other way round, the SDK builds it a directory and copies its credentials there, reading the stored sign-in
        # to do so. Claude Code's notes about its surroundings are given back to it so that it says them once
        # (they hold the account's email address, so they stay in this process's memory and go nowhere else).
        told = [] if told is None else told
        how = {"session_on_disk": True, "prefix_tool_names": False, "announcements": tuple(told)}
    try:
        reply = await sdk.single_inference(request["messages"], tools=tools, options=made,
                                           server_name=SERVER, on_stream_event=relay(emit), **how)
    except sdk.InferenceBoundaryError as exc:
        # A status Freehand does not retry: a tool may have run, or the reply may answer another request.
        raise ClaudeTurnError(f"Claude Code went beyond one model request; its reply was discarded ({exc}).") from None
    except sdk.SingleInferenceError as exc:
        # No status means no answer from the service at all, which Freehand may try again.
        raise ClaudeTurnError(str(exc), exc.status or 0) from None
    except ValueError as exc:
        raise ClaudeTurnError(f"Claude Code cannot be given this conversation unchanged: {exc}") from None
    if reply.appended_text is not None:
        raise ClaudeTurnError("Claude Code added text of its own to the conversation; the reply was discarded.")
    out = {"content": reply.content, "stop_reason": reply.stop_reason, "usage": reply.usage, "model": reply.model,
           "ended": reply.result_subtype}
    if request.get("sign_in"):
        source = reply.init.get("apiKeySource")
        if source != "none":
            raise ClaudeTurnError(NOT_THE_SIGN_IN.format(source=str(source)))
        remember(told, reply.announcements)
        if reply.rate_limits:
            out["plan"] = reply.rate_limits[-1]
    return out


async def serve(emit: Callable[[dict], Any]) -> None:
    try:
        import claude_agent_sdk as sdk
        usable = hasattr(sdk, "single_inference")
    except ImportError:
        usable = False
    told: list = []
    while line := await asyncio.to_thread(sys.stdin.readline):
        try:
            request = json.loads(line)
            if not usable:
                raise ClaudeTurnError(INSTALL)
            if request.get("operation") != "call":
                raise ClaudeTurnError("Unknown Claude Code adapter operation.")
            emit({"result": await call(sdk, request, emit, told)})
        except ClaudeTurnError as exc:
            emit({"error": str(exc), "status": exc.status})
        except Exception:
            # The SDK's own message may quote the request or the service; say only what the person can act on.
            emit({"error": "The Claude Agent SDK could not complete this request. Check the claude executable, the "
                  "address and the key; see docs/claude-agent.md.", "status": 400})


def main() -> None:
    output = sys.stdout
    # SDK diagnostics must not share the protocol stream.
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        def emit(message: dict) -> None:
            output.write(json.dumps(message) + "\n")
            output.flush()
        asyncio.run(serve(emit))


if __name__ == "__main__":
    main()
