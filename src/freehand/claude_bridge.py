"""Experimental SDK session driver. No provider registration, login or production tool authorization."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
import re

from freehand.runtime import providers
from freehand.runtime.agent import Cancelled
from freehand.runtime.claude import DIVERGED, UNCERTAIN, Session, SessionError, fingerprint

TOOL = "mcp__freehand__bash"


class Bridge:
    def __init__(self, agent, *, authorize=None, notify=None):
        self.agent = agent
        self.authorize = authorize
        self.notify = notify
        self.client = None
        self.pending = None
        self.running = False
        self.stopped = False
        self.initialized = False
        self.permitted = False
        self.offered = {}
        self.worker = None

    def authorized(self, name, args):
        return (self.initialized and self.running and not self.stopped and name == TOOL and self.authorize is not None
                and self.authorize(args) is True)

    async def before(self, event, call_id, context):
        # The Python SDK's MCP callback only gets arguments. Require a single unambiguous hook match.
        name, args = event["tool_name"], event["tool_input"]
        # Control callbacks can reach the SDK before the consumer drains the corresponding assistant message.
        for _ in range(50):
            if call_id in self.offered or self.stopped or not self.running:
                break
            await asyncio.sleep(0.01)
        if (not self.authorized(name, args) or event.get("agent_id") or event.get("tool_use_id") != call_id
                or self.pending is not None or self.offered.pop(call_id, None) != fingerprint(args)):
            return self.reject()
        try:
            self.session.reserve(call_id, args)
        except (SessionError, Cancelled):
            return self.reject()
        self.pending = (call_id, fingerprint(args))
        return {}

    def reject(self):
        self.stopped = True
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                       "permissionDecisionReason": "Unexpected or unapproved tool call."}}

    async def permission(self, name, args, context):
        if (not self.permitted and not context.agent_id and self.authorized(name, args)
                and self.pending == (context.tool_use_id, fingerprint(args))):
            self.permitted = True
            return self.sdk.PermissionResultAllow()
        self.stopped = True
        return self.sdk.PermissionResultDeny(message="Tool request rejected.", interrupt=True)

    async def handoff(self, args):
        pending, self.pending = self.pending, None
        if not self.permitted or not pending or pending[1] != fingerprint(args) or not self.authorized(TOOL, args):
            self.stopped = True
            return {"content": [{"type": "text", "text": "No matching tool permission."}], "is_error": True}
        self.permitted = False
        try:
            self.worker = asyncio.create_task(asyncio.to_thread(self.session.execute, pending[0], args, approved=True))
            result = await asyncio.shield(self.worker)
        except BaseException:
            self.stopped = True
            self.agent.cancel()
            raise
        success = result.splitlines()[-1].startswith("[exit 0,")
        return {"content": [{"type": "text", "text": result}], "is_error": not success}

    def checkpoint(self, expected=None):
        state = self.session.state
        messages = self.sdk.get_session_messages(state["native"], directory=state["cwd"])
        if (not messages or messages[-1].type != "assistant" or (expected and messages[-1].uuid != expected)
                or any(m.session_id != state["native"] for m in messages)):
            return None
        return fingerprint([(m.uuid, m.type, m.message) for m in messages])

    async def wait_for_tool(self, client):
        # Initialization can precede MCP discovery. Do not send a prompt with an incomplete inventory.
        for _ in range(50):
            status = await client.get_mcp_status()
            servers = status.get("mcpServers", [])
            if len(servers) == 1 and servers[0].get("name") == "freehand":
                server = servers[0]
                if server.get("status") == "connected" and [t["name"] for t in server.get("tools", [])] == ["bash"]:
                    return
            await asyncio.sleep(0.1)
        raise SessionError("Claude did not connect exclusively to Freehand's bash tool.")

    @asynccontextmanager
    async def connect(self, *, cli_path=None):
        endpoint = os.environ.get("ANTHROPIC_BASE_URL", "")
        if (not re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}", endpoint)
                or not os.getenv("ANTHROPIC_API_KEY") or not os.getenv("CLAUDE_CONFIG_DIR") or not cli_path):
            raise SessionError("Only isolated loopback tests with a synthetic API key are supported.")
        try:
            import claude_agent_sdk as sdk
        except ImportError:
            raise SessionError("Install the test SDK with uv run --with claude-agent-sdk==0.2.199.") from None
        self.sdk = sdk
        with self.agent._session_lock():
            # Agent.start() repairs incomplete calls. For native sessions an incomplete call must remain unresolved.
            if self.agent.load_state() and "claude_agent" not in self.agent.meta:
                raise SessionError(DIVERGED)
            self.agent.load_config()
            self.agent.provider = providers.Chat()
            self.agent.load_prompt()
            self.session = Session(self.agent, {"sdk": sdk.__version__, "tool": TOOL, "mode": "default",
                                                "endpoint": endpoint, "config": self.agent.cfg})
            state = self.session.state
            resume = bool(state["completed"])
            if resume and self.checkpoint() != state["checkpoint"]:
                raise SessionError(DIVERGED)
            spec, = self.agent.tools
            tool = sdk.tool("bash", spec["description"], spec["parameters"])(self.handoff)
            server = sdk.create_sdk_mcp_server(name="freehand", tools=[tool])
            options = sdk.ClaudeAgentOptions(
                cli_path=cli_path, cwd=state["cwd"], model=state["model"], system_prompt=self.agent.prompt,
                session_id=None if resume else state["native"], resume=state["native"] if resume else None,
                tools=[], skills=[], setting_sources=[], strict_mcp_config=True, mcp_servers={"freehand": server},
                permission_mode="default", can_use_tool=self.permission, include_partial_messages=True,
                hooks={"PreToolUse": [sdk.HookMatcher(hooks=[self.before], on_failure="block")]},
                verbatim_prompts=True, env={"ENABLE_TOOL_SEARCH": "false", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"})
            async with sdk.ClaudeSDKClient(options=options) as client:
                info = await client.get_server_info() or {}
                account = info.get("account") or {}
                if (account.get("apiKeySource") != "ANTHROPIC_API_KEY" or account.get("tokenSource") != "none"
                        or account.get("apiProvider") != "firstParty"):
                    raise SessionError("The experiment requires explicit API-key authentication.")
                if info.get("sandbox_enabled") is not False or info.get("current_permission_mode") != "default":
                    raise SessionError("Cannot enforce this Claude session's sandbox or permissions.")
                self.models = [m["value"] for m in info.get("models", []) if isinstance(m.get("value"), str)]
                await self.wait_for_tool(client)
                self.client = client
                try:
                    yield self
                finally:
                    self.client = None
                    if self.worker:
                        if not self.worker.done():
                            self.agent.cancel()
                        await asyncio.gather(self.worker, return_exceptions=True)

    async def cancel(self):
        self.stopped = True
        self.agent.cancel()
        if self.client and self.running:
            await self.client.interrupt()

    async def submit(self, text):
        if self.stopped or self.running or not self.client:
            raise SessionError(UNCERTAIN)
        if self.session.state["completed"] and self.checkpoint() != self.session.state["checkpoint"]:
            raise SessionError(DIVERGED)
        self.session.begin(text)
        self.running = True
        last_reply = None
        try:
            await self.client.query(text)
            async for message in self.client.receive_response():
                if self.stopped:
                    raise SessionError(UNCERTAIN)
                if isinstance(message, self.sdk.SystemMessage) and message.subtype == "init":
                    if (message.data["session_id"] != self.session.state["native"]
                            or message.data["tools"] != [TOOL]
                            or message.data.get("apiKeySource") != "ANTHROPIC_API_KEY"):
                        raise SessionError("Unexpected Claude session or tool inventory.")
                    self.initialized = True
                elif isinstance(message, self.sdk.StreamEvent) and self.notify:
                    self.notify(message.event)
                elif isinstance(message, self.sdk.AssistantMessage):
                    if message.error or message.parent_tool_use_id:
                        raise SessionError("Claude rejected the request or started an unexpected agent.")
                    last_reply = message.uuid
                    for part in message.content:
                        if isinstance(part, self.sdk.TextBlock):
                            self.session.append({"role": "assistant", "content": part.text})
                        elif isinstance(part, self.sdk.ToolUseBlock):
                            if (part.name != TOOL or part.id in self.session.state["seen"]
                                    or part.id in self.offered or not part.id):
                                raise SessionError("Unexpected or duplicate Claude tool.")
                            self.offered[part.id] = fingerprint(part.input)
                elif isinstance(message, self.sdk.ResultMessage):
                    if (message.is_error or message.subtype != "success" or message.deferred_tool_use
                            or self.offered or not self.initialized or not last_reply):
                        raise SessionError("Claude did not complete the turn.")
                    # The CLI can emit its result before its session writer has flushed the final assistant reply.
                    previous = self.session.state.get("checkpoint")
                    for _ in range(40):
                        checkpoint = self.checkpoint(last_reply)
                        if checkpoint and checkpoint != previous:
                            break
                        await asyncio.sleep(0.05)
                    else:
                        raise SessionError(UNCERTAIN)
                    self.session.complete(message.session_id, checkpoint,
                                          {"tokens": message.usage, "cost_usd": message.total_cost_usd})
                    return message.result
            raise SessionError(UNCERTAIN)
        except BaseException:
            self.stopped = True
            self.agent.cancel()
            raise
        finally:
            self.running = False
