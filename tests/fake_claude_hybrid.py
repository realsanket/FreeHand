"""Persistent scripted SDK peer. Its private test data is independent of Claude Code's session files."""
import json
from pathlib import Path
import sys
import uuid

from fake_claude_cli import acknowledge, mcp, receive, response, send


def option(name):
    return next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--" + name + "=")), None)


def main():
    init = receive()
    callback, = init["request"]["hooks"]["PreToolUse"][0]["hookCallbackIds"]
    send(type="control_response", response={"subtype": "success", "request_id": init["request_id"], "response": {
        "hook_on_failure_supported": True, "current_permission_mode": "default", "sandbox_enabled": False,
        "account": {"apiKeySource": "ANTHROPIC_API_KEY", "tokenSource": "none", "apiProvider": "firstParty"},
        "models": [{"value": "sonnet"}]}})
    path = Path("../peer.json")
    sid = option("resume") or option("session-id")
    if option("resume"):
        history = json.loads(path.read_text())
        assert history[-1]["session_id"] == sid
    else:
        assert not path.exists()
        history = []
    steps = json.loads(Path("../steps.json").read_text())
    tool = "mcp__freehand__bash"
    n = 0

    def remember(role, content):
        history.append({"uuid": str(uuid.uuid4()), "session_id": sid, "type": role,
                        "message": {"role": role, "content": content}})

    for line in sys.stdin:
        prompt = json.loads(line)
        if prompt.get("request", {}).get("subtype") == "mcp_status":
            server = {"name": "freehand", "status": "connected", "tools": [{"name": "bash"}]}
            send(type="control_response", response={"subtype": "success", "request_id": prompt["request_id"],
                                                    "response": {"mcpServers": [server]}})
            continue
        user = prompt["message"]["content"]
        remember("user", user)
        send(type="system", subtype="init", session_id=sid, tools=[tool], apiKeySource="ANTHROPIC_API_KEY")
        if not n:
            mcp(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "offline", "version": "1"}})
            response(1)
            mcp(2, "notifications/initialized", {}, notification=True)
            response(2)
        for block in steps[user]:
            n += 1
            remember("assistant", [block])
            if block["type"] == "text":
                send(type="stream_event", uuid=str(uuid.uuid4()), session_id=sid,
                     event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": block["text"]}})
            send(type="assistant", session_id=sid, uuid=history[-1]["uuid"],
                 message={"model": "sonnet", **history[-1]["message"]})
            if block["type"] == "text":
                continue
            args, key = block["input"], block["id"]
            event = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": args, "tool_use_id": key}
            send(type="control_request", request_id="hook", request={"subtype": "hook_callback", "input": event,
                 "tool_use_id": key, "callback_id": callback})
            assert not receive()["response"]["response"]
            send(type="control_request", request_id="permit", request={"subtype": "can_use_tool", "tool_name": tool,
                 "tool_use_id": key, "input": args})
            assert receive()["response"]["response"]["behavior"] == "allow"
            mcp(n + 10, "tools/call", {"name": "bash", "arguments": args})
            reply = receive()
            if reply["type"] == "control_request":
                assert reply["request"]["subtype"] == "interrupt"
                acknowledge(reply)
                send(type="result", session_id=sid, subtype="error_during_execution", is_error=True,
                     duration_ms=1, duration_api_ms=1, num_turns=1)
                return
            result = reply["response"]["response"]["mcp_response"]["result"]
            remember("user", [{"type": "tool_result", "tool_use_id": key, "content": result["content"],
                               "is_error": result["isError"]}])
        path.write_text(json.dumps(history))
        send(type="result", session_id=sid, subtype="success", is_error=False, result=block["text"],
             duration_ms=1, duration_api_ms=1, num_turns=len(steps[user]),
             usage={"input_tokens": 25, "output_tokens": 10}, total_cost_usd=0.001)


if __name__ == "__main__":
    main()
