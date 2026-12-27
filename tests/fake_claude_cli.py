"""Scripted stdio peer for test_claude_agent. Never start Claude Code or contact a service."""
import json
import os
from pathlib import Path
import sys


def send(**message):
    print(json.dumps(message), flush=True)


def receive():
    return json.loads(sys.stdin.readline())


def acknowledge(message):
    send(type="control_response", response={"subtype": "success", "request_id": message["request_id"],
                                            "response": {}})


def mcp(number, method, params, *, notification=False):
    message = {"jsonrpc": "2.0", "method": method, "params": params}
    if not notification:
        message["id"] = number
    send(type="control_request", request_id=str(number),
         request={"subtype": "mcp_message", "server_name": "freehand", "message": message})


def response(number):
    reply = receive()["response"]
    assert reply["request_id"] == str(number)
    return reply["response"]["mcp_response"]["result"]


def main():
    init = receive()
    assert init["request"]["subtype"] == "initialize"
    assert init["request"]["skills"] == []
    acknowledge(init)
    prompt = receive()
    assert prompt["type"] == "user" and prompt["client_composed"]
    mcp(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "offline", "version": "1"}})
    response(1)
    mcp(2, "notifications/initialized", {}, notification=True)
    response(2)
    mcp(3, "tools/list", {})
    tools = response(3)["tools"]
    Path("request.json").write_text(json.dumps({"argv": sys.argv[1:], "tools": tools, "message": prompt["message"]}))

    args = {"command": "printf handoff", "description": "Print a test word"}
    for index, delta in enumerate([{"type": "text_delta", "text": "Checking."},
                                   {"type": "input_json_delta", "partial_json": json.dumps(args)}]):
        send(type="stream_event", uuid=str(index), session_id="offline",
             event={"type": "content_block_delta", "index": index, "delta": delta})
    call = {"name": "mcp__freehand__bash", "id": "one", "input": args}
    send(type="assistant", session_id="offline",
         message={"model": "offline", "role": "assistant", "content": [
             {"type": "text", "text": "Checking."}, {"type": "tool_use", **call}]})
    if os.environ["SCENARIO"] == "defer":
        callback, = init["request"]["hooks"]["PreToolUse"][0]["hookCallbackIds"]
        event = {"hook_event_name": "PreToolUse", "tool_name": call["name"], "tool_input": args,
                 "tool_use_id": call["id"]}
        send(type="control_request", request_id="hook", request={"subtype": "hook_callback", "input": event,
             "tool_use_id": call["id"], "callback_id": callback})
        reply = receive()["response"]["response"]
        assert reply["hookSpecificOutput"]["permissionDecision"] == "defer"
        send(type="result", session_id="offline", subtype="success", is_error=False, stop_reason="tool_deferred",
             duration_ms=10, duration_api_ms=5, num_turns=1, deferred_tool_use=call)
        sys.stdin.read()
        return
    mcp(4, "tools/call", {"name": "unknown", "arguments": args})
    assert response(4)["isError"]
    mcp(5, "tools/call", {"name": "bash", "arguments": args})
    if os.environ["SCENARIO"] == "interrupt":
        interrupt = receive()
        assert interrupt["request"]["subtype"] == "interrupt"
        send(type="control_cancel_request", request_id="5")
        acknowledge(interrupt)
        reason = "interrupted"
    else:
        result = response(5)
        Path("result.json").write_text(json.dumps(result))
        reason = "tool_use"
    # Synthetic terminal event. This does not measure native request counts or enforce a turn bound.
    send(type="result", session_id="offline", subtype="error_max_turns", is_error=True, stop_reason=reason,
         duration_ms=10, duration_api_ms=5, num_turns=1, usage={"input_tokens": 12, "output_tokens": 5},
         total_cost_usd=0.001)
    sys.stdin.read()


if __name__ == "__main__":
    main()
