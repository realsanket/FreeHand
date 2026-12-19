"""Claude through the official Claude Code runtime, one reply at a time (the `claude_agent` setting).

Standard library only. `ClaudeTurn` builds the request the Anthropic provider would send and gives it to
`python -m freehand.claude_turn`, which has Claude Code send it to the model once and returns the reply. The loop, the
transcript, the tools and their execution stay Freehand's. docs/claude-agent.md says what Claude Code adds to the
request on the way.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

try:
    from . import auth, providers, pylaunch
except ImportError:
    import auth
    import providers
    import pylaunch

INSTALL = ("The claude_agent setting needs the Claude Agent SDK that has single_inference() in Freehand's own "
           "environment, and the claude executable: see docs/claude-agent.md.")
RESULTS_LAST = ("Claude Code adds a line of its own after tool results that no text follows, and the transcript "
                "would not hold it. Keep status_line on while claude_agent is set.")
NO_SIGN_IN = "Claude Code is given an Anthropic API key and nothing else: no Claude sign-in is read or offered."
# claude_agent "sign_in": Claude Code answers with the sign-in it holds itself, and Freehand gives it no key. Anthropic
# lets an application route requests through a Claude subscription only with its approval, so this stays off unless
# the person turns it on for themselves on their own machine. docs/claude-agent.md has the terms it rests on.
SIGN_IN = "sign_in"
SIGN_IN_SWITCH = "FREEHAND_CLAUDE_SIGN_IN"
SIGN_IN_OFF = ("Claude Code's own sign-in is not a route Freehand offers: Anthropic's terms let an application send "
               "requests under a Claude subscription only with Anthropic's approval. Nothing was sent, and no API key "
               "is used in its place. docs/claude-agent.md says what this is and when it may be used.")
SIGN_IN_ADDRESS = ("With Claude Code's own sign-in, requests go to Anthropic's own address and nowhere else: a sign-in "
                   "is never sent to another address. Unset api_base, or use an API key.")
SIGN_IN_REFUSED = ("Anthropic did not accept Claude Code's sign-in (HTTP 401): {detail} Sign in again with "
                   "`claude auth login`. No API key is used in its place.")
EXTRA_USAGE = ("Claude Code reports that this reply was billed as extra usage on the Claude account, beyond the "
               "plan's limit.")
UNKNOWN_ROUTE = 'claude_agent is true (an Anthropic API key) or "sign_in"; {value!r} is neither, so nothing was sent.'
# What would choose Claude Code's sign-in, endpoint or settings for it. Freehand names those itself, for each request.
THEIRS = ("ANTHROPIC_", "CLAUDE_", "AWS_BEARER_TOKEN_BEDROCK")


class ClaudeTurnError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status
        self.answered = False


def adapter_env(env: Any = None) -> dict[str, str]:
    """The adapter's environment: this process's, without the variables that configure Claude Code."""
    out = {k: v for k, v in pylaunch.child_env(env).items() if not k.startswith(THEIRS)}
    out["PYTHONUNBUFFERED"] = "1"
    return out


def config_dir() -> str:
    """Claude Code's configuration directory for these calls: Freehand's own, so the person's Claude Code settings,
    sessions and sign-in are neither read nor written."""
    path = auth.home() / "claude-agent"
    path.mkdir(mode=0o700, exist_ok=True)
    return str(path)


class Bridge:
    """JSON lines to and from the adapter process, which holds the Python 3.10+ SDK."""

    def __init__(self) -> None:
        self.process: Any = None
        self.events: Any = queue.Queue()
        self.lock = threading.Lock()

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        python = os.environ.get("FREEHAND_CLAUDE_PYTHON") or sys.executable
        try:
            proc = subprocess.Popen(pylaunch.module_command("freehand.claude_turn", python=python),
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    text=True, encoding="utf-8", env=adapter_env(),
                                    # Its own process group: stopping a call stops Claude Code with the adapter.
                                    start_new_session=os.name != "nt")
        except OSError:
            raise ClaudeTurnError("Could not start the Claude Code adapter. " + INSTALL) from None
        self.process = proc
        atexit.register(self.close)
        events: Any = queue.Queue()
        self.events = events

        def read() -> None:
            try:
                for line in proc.stdout:
                    try:
                        events.put(json.loads(line))
                    except ValueError:
                        events.put({"error": "The Claude Code adapter sent an invalid response."})
                        return
            except (OSError, ValueError):
                pass
            finally:
                events.put({"error": "The Claude Code adapter stopped."})
        threading.Thread(target=read, name="freehand-claude", daemon=True).start()

    def request(self, operation: str, data: dict[str, Any], *, timeout: float = 300,
                notify: Callable[[dict[str, Any]], Any] | None = None,
                check: Callable[[], Any] | None = None) -> Any:
        with self.lock:
            self.start()
            try:
                proc, events = self.process, self.events
                payload = json.dumps({"operation": operation, **data}) + "\n"

                def write() -> None:
                    try:
                        proc.stdin.write(payload)
                        proc.stdin.flush()
                    except (OSError, ValueError):
                        events.put({"error": "Could not send the request to the Claude Code adapter."})
                # A large transcript must not block the person's stop while it is written.
                threading.Thread(target=write, name="freehand-claude-write", daemon=True).start()
                deadline = time.monotonic() + timeout
                while True:
                    if check:
                        check()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ClaudeTurnError("Claude Code timed out.", 0)
                    try:
                        message = events.get(timeout=min(remaining, 0.1))
                    except queue.Empty:
                        continue
                    if not isinstance(message, dict):
                        raise ClaudeTurnError("The Claude Code adapter sent an invalid response.", 0)
                    if "error" in message:
                        # No status: no answer came at all (the adapter or Claude Code stopped, or never started).
                        error = ClaudeTurnError(str(message["error"]), int(message.get("status") or 0))
                        error.answered = "status" in message         # said by the adapter, which is still usable
                        raise error
                    if "result" in message:
                        return message["result"]
                    deadline = time.monotonic() + timeout       # the reply is arriving
                    if notify:
                        notify(message)
            except BaseException as exc:
                if not getattr(exc, "answered", False):
                    # Whatever was in flight is abandoned with its process: no reply of it may be used later.
                    self.close()
                raise

    def close(self) -> None:
        atexit.unregister(self.close)
        proc, self.process = self.process, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for pipe in (proc.stdin, proc.stdout):
            if pipe:
                pipe.close()


def results_last(messages: list[dict[str, Any]]) -> bool:
    """Whether the request ends with tool results and no text after them."""
    content = messages[-1].get("content") if messages else None
    return (isinstance(content, list) and bool(content)
            and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content))


class ClaudeTurn(providers.Anthropic):
    """The Anthropic provider's transcript, tools and request; Claude Code's runtime as the way to the model."""

    def __init__(self) -> None:
        self.bridge: Any = None

    def close(self) -> None:
        if self.bridge is not None:
            self.bridge.close()

    def body(self, agent: Any) -> dict[str, Any]:
        """The request as the Anthropic provider would send it, less what Claude Code does not let a host decide."""
        cfg = agent.cfg
        params = self.params(agent)
        unsupported = [name for name in ("request_extra", "gateway", "accounts") if cfg.get(name)]
        if "tool_choice" in params:
            unsupported.append("parallel_tool_calls")
        if cfg.get("auth") not in (None, "auto", "api_key"):
            unsupported.append("auth")
        if unsupported:
            raise providers.HTTPStatusError(400, "Claude Code has no way to apply these settings, so they cannot be "
                                            "used with claude_agent: " + ", ".join(unsupported) + ".")
        # Claude Code takes no mid-conversation system message from a transcript; such a note goes as user text, as
        # it does for every model that takes none.
        messages = [dict(m, role="user") if m.get("role") == "system" else m for m in params["messages"]]
        if results_last(messages):
            raise providers.HTTPStatusError(400, RESULTS_LAST)
        return {"model": params["model"], "system": params["system"], "messages": messages,
                "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                          for t in params["tools"]],
                "max_tokens": params["max_tokens"], "thinking": params.get("thinking"),
                "effort": (params.get("output_config") or {}).get("effort"), "workdir": cfg.get("workdir")}

    def connection(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        """Who signs the request and where it goes. One route or the other, by the setting alone: a route that cannot
        be used is an error, never a reason to take the other one."""
        route = agent.cfg.get("claude_agent")
        base = str(agent.cfg.get("api_base") or self.api_base).rstrip("/")
        if route == SIGN_IN:
            if os.environ.get(SIGN_IN_SWITCH) != "1":
                raise providers.HTTPStatusError(400, SIGN_IN_OFF)
            if base != self.api_base:
                raise providers.HTTPStatusError(400, SIGN_IN_ADDRESS)
            # No key and no address. The directory is the person's own Claude Code's, where its sign-in is: only the
            # name their shell gives it is passed on, and Claude Code finds the rest itself.
            return {"sign_in": True, "claude_config_dir": os.environ.get("CLAUDE_CONFIG_DIR") or None}
        if route is not True:
            raise providers.HTTPStatusError(400, UNKNOWN_ROUTE.format(value=route))
        if not token or kind != "api_key":
            # Freehand's own words about where a key comes from follow this in what the person reads.
            env = providers.key_env(agent.cfg, self)
            message = (f"No key was found in {env}. " if env else "") + NO_SIGN_IN
            raise providers.HTTPStatusError(401, json.dumps({"error": {"type": "authentication_error",
                                                                       "message": message}}))
        return {"key": token, "api_base": None if base == self.api_base else base, "config_dir": config_dir()}

    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        body = self.body(agent)
        # Beside the request, never in it: the request is what the call trace keeps.
        connection = self.connection(agent, token, kind)
        agent.sending(body, "messages")
        agent._last_transport = "claude-agent-sdk"
        agent._last_wire = None                    # a prompt-cache keep-alive would be a request beside the runtime
        if self.bridge is None:
            self.bridge = Bridge()
        agent._resp = self.bridge

        def notify(message: dict[str, Any]) -> None:
            if message.get("event"):
                agent._response_started = True
                agent._on_stream(message["event"], message.get("data") or {})
        try:
            data = self.bridge.request("call", {**body, **connection}, timeout=providers.response_timeout(agent),
                                       notify=notify, check=agent._check_cancel)
        except ClaudeTurnError as exc:
            agent._check_cancel()
            if exc.status == 401 and connection.get("sign_in"):
                # Freehand's words for a 401 are about an API key, and there is none on this route.
                raise providers.HTTPStatusError(400, SIGN_IN_REFUSED.format(detail=str(exc))) from None
            if exc.status:
                # Freehand's own rules decide what is tried again: Claude Code is told to retry nothing.
                raise providers.HTTPStatusError(exc.status, str(exc)) from None
            raise providers.StreamInterrupted(str(exc)) from None
        finally:
            agent._resp = None
        plan = data.get("plan") or {}
        if plan.get("isUsingOverage") or plan.get("overageInUse") or plan.get("rateLimitType") == "overage":
            agent.log(EXTRA_USAGE)      # the account's own setting, and not Freehand's to stop: but never unsaid
        stop = data.get("stop_reason")
        details = {"reason": stop}
        return {"output": data.get("content") or [], "model": data.get("model"), "stop_reason": stop,
                "status": "incomplete" if stop in ("max_tokens", "model_context_window_exceeded") else "completed",
                "incomplete_details": details if stop in ("max_tokens", "refusal", "model_context_window_exceeded")
                else None,
                "refusal": {"type": "refusal"} if stop == "refusal" else None,
                "input_transformations": None, "usage": self.usage(data)}
