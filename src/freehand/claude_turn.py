"""One-reply adapter for the official Claude Agent SDK, isolated from the Python 3.9 agent runtime.

No tool runs here. Each request hands Freehand's whole conversation to a fresh Claude Code process, which sends it to
the model once. The reply's tool calls go back to Freehand unexecuted, and the process is gone when the call returns.
The counterpart of copilot_bridge.py; see docs/claude-agent.md.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import sys
from typing import Any, Callable

from freehand.runtime.claude_turn import INSTALL, ClaudeTurnError

SERVER = "freehand"            # the model is offered Freehand's tools as mcp__freehand__<name>
EFFORTS = ("low", "medium", "high", "xhigh", "max")
NO_CLI = ("The claude executable was not found. Install Claude Code, or name the executable with "
          "FREEHAND_CLAUDE_CLI.")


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
        extra_args={"bare": None})


async def call(sdk: Any, request: dict, emit: Callable[[dict], Any]) -> dict:
    tools = [sdk.HostTool(t["name"], t["description"], t["input_schema"]) for t in request.get("tools") or []]
    try:
        reply = await sdk.single_inference(request["messages"], tools=tools, options=options(sdk, request),
                                           server_name=SERVER, on_stream_event=relay(emit))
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
    return {"content": reply.content, "stop_reason": reply.stop_reason, "usage": reply.usage, "model": reply.model,
            "ended": reply.result_subtype}


async def serve(emit: Callable[[dict], Any]) -> None:
    try:
        import claude_agent_sdk as sdk
        usable = hasattr(sdk, "single_inference")
    except ImportError:
        usable = False
    while line := await asyncio.to_thread(sys.stdin.readline):
        try:
            request = json.loads(line)
            if not usable:
                raise ClaudeTurnError(INSTALL)
            if request.get("operation") != "call":
                raise ClaudeTurnError("Unknown Claude Code adapter operation.")
            emit({"result": await call(sdk, request, emit)})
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
