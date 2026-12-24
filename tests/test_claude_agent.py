"""Offline feasibility gate. The optional Python SDK talks only to our fake executable."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

from fakes import expected_prompt, make_session, transcript
from freehand.runtime import providers
from freehand.runtime.agent import Agent


def test_unavailable_adapter_does_not_replace_a_connection_or_convert_history(tmp_path):
    agent = Agent(make_session(tmp_path, "", provider=providers.ANTHROPIC))
    agent.start()
    agent.items = [agent.provider.user([{"type": "input_text", "text": "original"}])]
    agent.save_transcript()
    path = agent.h / "transcript.json"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="cannot move"):
        agent.switch_api("offline", "claude-session")
    assert type(agent.provider) is providers.Anthropic
    assert path.read_bytes() == before
    # The session driver this file tests is no provider. The claude-agent provider is the one-reply route
    # (claude_turn, tests/test_claude_turn.py), which Freehand's own loop drives.
    assert "claude-session" not in providers.PROVIDERS
    assert providers.PROVIDERS["claude-agent"] is providers.ClaudeAgent


def run_tool_turn(agent, call_id, text, args):
    """Inject one synthetic assistant response into the real loop, stopping before a second model call."""
    assert args["command"] == "printf handoff"
    call = {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": json.dumps(args)}}
    assistant = {"role": "assistant", "content": text, "tool_calls": [call]}
    agent.cfg["max_turns"] = 1
    agent.call_model = lambda: {"output": assistant, "status": "completed", "usage": {}}
    assert agent.run_turn()[0] == "stopped_max_turns"
    assert transcript(agent.h) == agent.items
    return assistant


def test_edited_history_cannot_be_reproduced_by_finishing_an_mcp_callback(tmp_path):
    agent = Agent(make_session(tmp_path, "", provider=providers.CHAT))
    agent.start()
    agent.items = [{"role": "user", "content": "original"}]
    agent.save_transcript()

    def edit(command):
        path = agent.h / "transcript.json"
        data = json.loads(path.read_text())
        data["items"][0]["content"] = "edited"
        path.write_text(json.dumps(data))

    agent.pre_bash_hook = edit
    assistant = run_tool_turn(agent, "one", "Checking.", {"command": "printf handoff", "description": "Print a word"})
    assert agent.items[0]["content"] == "edited"
    assert agent.items[1] == assistant
    assert agent.items[2]["tool_call_id"] == "one"
    assert agent.items[2]["content"].startswith("handoff\n[exit 0,")
    assert "loaded your edited transcript" in agent.items[3]["content"]
    assert agent.items[4]["content"].startswith("[harness] turn 1 | context ")
    # Resuming Freehand keeps the result. A Claude session would still start with "original".
    resumed = Agent(agent.h)
    assert resumed.start()
    assert resumed.items == agent.items and resumed.meta["bash_calls"] == 1


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    if importlib.util.find_spec("claude_agent_sdk") is None:
        pytest.skip("Run with uv run --with claude-agent-sdk==0.2.199 pytest -q tests/test_claude_agent.py")
    if os.name == "nt":
        pytest.skip("The fake CLI uses a POSIX executable script")
    for name in list(os.environ):
        if name not in ("PATH", "LANG", "TMPDIR", "FREEHAND_HOME"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.defpath)
    import claude_agent_sdk
    assert claude_agent_sdk.__version__ == "0.2.199"
    return claude_agent_sdk


@pytest.mark.parametrize("scenario", ["handoff", "blocked", "interrupt", "defer"])
def test_sdk_tool_round_trip(sdk, tmp_path, scenario):
    agent = Agent(make_session(tmp_path, "", provider=providers.CHAT))
    agent.start()
    agent.items = [{"role": "user", "content": "Test the handoff."}]
    agent.save_transcript()
    tool, = agent.tools
    cli = tmp_path / "fake-claude"
    cli.write_text("#!/usr/bin/env python3\n" + Path(__file__).with_name("fake_claude_cli.py").read_text())
    cli.chmod(0o700)
    checked = []

    def check(command):
        checked.append(command)
        if scenario == "blocked":
            return "test policy"

    agent.pre_bash_hook = check

    async def probe():
        pending = asyncio.get_running_loop().create_future()
        output = asyncio.get_running_loop().create_future()

        @sdk.tool(tool["name"], tool["description"], tool["parameters"])
        async def handoff(args):
            # One pending call only. The handler never invokes a shell or supplies a placeholder result.
            pending.set_result(args)
            return {"content": [{"type": "text", "text": await output}]}

        async def defer(event, call_id, context):
            assert event["tool_name"] == "mcp__freehand__bash" and call_id == "one"
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "defer"}}

        server = sdk.create_sdk_mcp_server(name="freehand", tools=[handoff])
        options = sdk.ClaudeAgentOptions(
            cli_path=str(cli), cwd=str(tmp_path), model="offline", system_prompt=agent.prompt,
            tools=[], skills=[], setting_sources=[], strict_mcp_config=True, mcp_servers={"freehand": server},
            hooks={"PreToolUse": [sdk.HookMatcher(hooks=[defer])]} if scenario == "defer" else None,
            max_turns=1, include_partial_messages=True, verbatim_prompts=True,
            env={"SCENARIO": scenario, "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1"})
        async with sdk.ClaudeSDKClient(options=options) as client:
            await client.query(agent.items[0]["content"])
            messages = client.receive_response()
            deltas = []
            async for message in messages:
                if isinstance(message, sdk.StreamEvent):
                    deltas.append(message.event["delta"])
                if isinstance(message, sdk.AssistantMessage):
                    break
            block = message.content[1]
            assert isinstance(block, sdk.ToolUseBlock) and block.name == "mcp__freehand__bash"
            assert deltas[0]["text"] == message.content[0].text
            assert json.loads(deltas[1]["partial_json"]) == block.input
            if scenario == "defer":
                terminal, = [item async for item in messages]
                assert terminal.stop_reason == "tool_deferred" and not pending.done()
                deferred = terminal.deferred_tool_use
                assert (deferred.id, deferred.name, deferred.input) == (block.id, block.name, block.input)
                return
            args = await pending
            assert args == block.input and args["command"] == "printf handoff"
            assert not checked
            if scenario == "interrupt":
                await client.interrupt()
            else:
                run_tool_turn(agent, block.id, message.content[0].text, args)
                result = agent.items[2]
                assert result["tool_call_id"] == block.id
                output.set_result(result["content"])
            async for message in messages:
                assert isinstance(message, sdk.ResultMessage)
            assert message.usage == {"input_tokens": 12, "output_tokens": 5}
            assert message.total_cost_usd == 0.001
            if scenario == "interrupt":
                assert message.stop_reason == "interrupted"
                return
            return output.result()

    result = asyncio.run(asyncio.wait_for(probe(), timeout=20))
    request = json.loads((tmp_path / "request.json").read_text())
    assert request["message"] == {"role": "user", "content": "Test the handoff."}
    assert "--system-prompt=" + expected_prompt(agent.h, agent.provider.image_part) in request["argv"]
    assert {"--tools=", "--strict-mcp-config", "--setting-sources=", "--max-turns=1",
            "--include-partial-messages", "--model=offline"} <= set(request["argv"])
    offered, = request["tools"]
    assert offered["name"] == "bash" and offered["description"] == tool["description"]
    assert offered["inputSchema"] == tool["parameters"]
    assert agent.meta["bash_calls"] == int(scenario == "handoff")
    path = tmp_path / "result.json"
    if scenario in ("interrupt", "defer"):
        assert not path.exists() and not checked
    else:
        assert checked == ["printf handoff"]
        assert json.loads(path.read_text())["content"][0]["text"] == result
        assert ("blocked by hook" if scenario == "blocked" else "handoff\n[exit 0,") in result
