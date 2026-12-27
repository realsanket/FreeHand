"""Unregistered hybrid session experiment. Claude drives continuation, Freehand records the visible exchange."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid

try:
    from . import agent as runtime
except ImportError:
    import agent as runtime


class SessionError(Exception):
    pass


DIVERGED = "Claude history or configuration changed. Restore the original session or start a new conversation."
UNCERTAIN = "An interrupted Claude turn may have run a command. Inspect the worktree and start a new conversation."


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


class Session:
    """Hold the agent's session lock for the lifetime of the bridge. Only clean turn boundaries can resume."""

    def __init__(self, agent, configuration):
        self.agent = agent
        self.path = agent.h / "transcript.json"
        self.inputs = [agent.h / name for name in ("config.json", "prompt.md")]
        self.original = [p.read_bytes() for p in self.inputs]
        self.identity = {
            "freehand": agent.meta["session_id"], "cwd": str(Path(agent.cfg["workdir"]).resolve()),
            "model": agent.cfg["model"], "configuration": fingerprint(configuration),
            "instructions": fingerprint([agent.prompt, agent.tools]),
        }
        self.state = agent.meta.get("claude_agent")
        if self.state is None:
            if agent.items or self.path.exists() or agent.meta["turn"]:
                raise SessionError(DIVERGED)
            self.state = {**self.identity, "native": str(uuid.uuid4()), "completed": 0, "phase": "ready",
                          "pending": None, "seen": [], "history": fingerprint([])}
            agent.meta["claude_agent"] = self.state
            agent.save_transcript()
            agent.save_meta()
        if self.state["phase"] != "ready":
            raise SessionError(UNCERTAIN)
        self.verify()

    def verify(self):
        if any(self.state.get(k) != v for k, v in self.identity.items()):
            raise SessionError(DIVERGED)
        try:
            if [p.read_bytes() for p in self.inputs] != self.original:
                raise SessionError(DIVERGED)
            disk = json.loads(self.path.read_bytes())["items"]
        except (OSError, ValueError, KeyError, TypeError):
            raise SessionError(DIVERGED) from None
        if disk != self.agent.items or fingerprint(disk) != self.state["history"]:
            raise SessionError(DIVERGED)

    def append(self, item):
        self.verify()
        self.agent.items.append(item)
        self.agent.save_transcript()
        self.state["history"] = fingerprint(self.agent.items)
        self.agent.save_meta()

    def begin(self, text):
        self.verify()
        if self.state["phase"] != "ready":
            raise SessionError(UNCERTAIN)
        self.agent._check_cancel()
        self.state["phase"] = "active"
        self.agent.meta["turn"] += 1
        self.agent.save_meta()
        self.append({"role": "user", "content": text})

    def reserve(self, call_id, args):
        self.verify()
        if (self.state["phase"] != "active" or not isinstance(call_id, str) or not call_id
                or call_id in self.state["seen"] or runtime.invalid_arguments("bash", args)):
            raise SessionError("Duplicate, overlapping or invalid Claude tool request.")
        self.agent._check_cancel()
        self.state["seen"].append(call_id)
        self.state["pending"] = {"id": call_id, "input": fingerprint(args)}
        self.state["phase"] = "pending"
        # Write ahead of execution. If the process disappears, reissuing this command is unsafe.
        call = {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": json.dumps(args)}}
        self.append({"role": "assistant", "content": "", "tool_calls": [call]})

    def execute(self, call_id, args, *, approved=False):
        self.verify()
        pending = {"id": call_id, "input": fingerprint(args)}
        if approved is not True or self.state["phase"] != "pending" or self.state["pending"] != pending:
            raise SessionError("No matching approved Claude tool request.")
        self.agent._check_cancel()
        self.state["phase"] = "executing"
        self.agent.save_meta()
        self.agent.meta["tool_calls"] += 1
        self.agent.observe("tool_start", name="bash", args=args)
        result = self.agent.tool_bash(args, self.agent.meta["tool_calls"])
        self.agent.observe("tool_end", name="bash", args=args, result=result)
        self.append({"role": "tool", "tool_call_id": call_id, "content": result})
        self.state.update(phase="active", pending=None)
        self.agent.save_meta()
        return result

    def complete(self, native_id, checkpoint, usage):
        self.verify()
        self.agent._check_cancel()
        if self.state["phase"] != "active" or native_id != self.state["native"] or not checkpoint:
            raise SessionError(UNCERTAIN)
        self.state.setdefault("turn_usage", []).append(usage)
        self.state.update(phase="ready", completed=self.agent.meta["turn"], checkpoint=checkpoint)
        self.agent.save_meta()
