"""Hybrid acceptance scenarios. Native CLI tests require an explicit path and never use a real API key."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import threading
from types import SimpleNamespace

import pytest

from fake_providers import text, tool_use
from fakes import make_session, transcript
from freehand.claude_bridge import Bridge, TOOL
from freehand.runtime.agent import Agent
from freehand.runtime.claude import Session, SessionError


def command(number, source):
    return tool_use(TOOL, number, command=source, description="Update or test the calculator")


BASIC = """def add(a, b):
    return a + b


def subtract(a, b):
    return a - b
"""
MORE = BASIC + """

def multiply(a, b):
    return a * b


def divide(a, b):
    return a // b
"""
FIXED = MORE.replace("//", "/")
FINAL = FIXED.replace("    return a / b", """    if b == 0:
        raise ValueError("division by zero")
    return a / b""")
CHECKS = """import calculator as c
assert c.add(1, 2) == 3 and c.subtract(5, 3) == 2
assert c.multiply(2, 4) == 8 and c.divide(5, 2) == 2.5
print("checks passed")
"""
ERROR_CHECK = """try:
    c.divide(1, 0)
except ValueError as exc:
    assert str(exc) == "division by zero"
else:
    raise AssertionError("missing error")
print("error handling passed")
"""


def write(source, name="calculator.py"):
    return f"cat > {name} <<'PYTHON'\n{source}PYTHON\n"


STEPS = {
    "Create a Python calculator with addition and subtraction.": [
        command(1, write(BASIC)), text("Created add and subtract.")],
    "Add multiplication and division.": [
        command(2, write(MORE) + write(CHECKS, "checks.py")), text("Added multiply and divide.")],
    "Run the tests and fix any failures.": [
        command(3, "python3 checks.py"), command(4, write(FIXED) + "python3 checks.py"),
        text("Fixed division and ran the checks.")],
    "Explain the implementation and add error handling.": [
        command(5, write(FINAL) + write(CHECKS + ERROR_CHECK, "checks.py") + "python3 checks.py"),
        text("Four functions implement arithmetic. Division rejects a zero divisor.")],
}
CALLS = [b for blocks in STEPS.values() for b in blocks if b["type"] == "tool_use"]


def project(tmp_path):
    return make_session(tmp_path, "", model="sonnet", provider="openai-chat",
                        shell_environment_policy={"inherit": "core"})


def test_closed_without_explicit_test_auth(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    async def open_session():
        async with Bridge(Agent(project(tmp_path))).connect():
            pytest.fail("opened a session")

    with pytest.raises(SessionError, match="synthetic API key"):
        asyncio.run(open_session())


def test_pending_command_is_never_replayed(tmp_path):
    h = project(tmp_path)
    agent = Agent(h)
    agent.start()
    session = Session(agent, {})
    session.begin("create")
    args = CALLS[0]["input"]
    session.reserve("one", args)
    with pytest.raises(SessionError, match="approved"):
        session.execute("one", args)
    with pytest.raises(SessionError, match="approved"):
        session.execute("one", CALLS[1]["input"], approved=True)
    session.execute("one", args, approved=True)
    with pytest.raises(SessionError, match="Duplicate"):
        session.reserve("one", args)
    assert agent.meta["bash_calls"] == 1
    # A crash after execution but before Claude's final response must not be retried.
    other = Agent(h)
    other.start()
    with pytest.raises(SessionError, match="interrupted"):
        Session(other, {})


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("POSIX test commands")
    for key in list(os.environ):
        if key not in ("TMPDIR", "LANG", "FREEHAND_HOME", "FREEHAND_TEST_CLAUDE_CLI"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.defpath)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", secrets.token_hex(24))
    sdk = pytest.importorskip("claude_agent_sdk")
    assert sdk.__version__ == "0.2.199"
    return sdk


@pytest.fixture
def peer(tmp_path, monkeypatch, isolated):
    cli = tmp_path / "fake-claude"
    cli.write_text("#!/usr/bin/env python3\n" + Path(__file__).with_name("fake_claude_hybrid.py").read_text())
    cli.chmod(0o700)
    shutil.copy(Path(__file__).with_name("fake_claude_cli.py"), tmp_path)
    (tmp_path / "steps.json").write_text(json.dumps(STEPS))

    def history(sid, directory):
        return [SimpleNamespace(**m) for m in json.loads((tmp_path / "peer.json").read_text())]

    monkeypatch.setattr(isolated, "get_session_messages", history)
    return str(cli)


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 60))


def allowed(args):
    return any(args == call["input"] for call in CALLS)


async def calculator(tmp_path, cli):
    h = project(tmp_path)
    work = tmp_path / "work"
    commands, events = [], []
    prompts = list(STEPS)
    for indices in ([0, 1, 2], [3]):
        agent = Agent(h)
        agent.pre_bash_hook = commands.append
        async with Bridge(agent, authorize=allowed, notify=events.append).connect(cli_path=cli) as bridge:
            state = bridge.session.state
            if not indices[0]:
                sid = state["native"]
            else:
                assert state["native"] == sid and state["completed"] == 3
            for i in indices:
                reply = await bridge.submit(prompts[i])
                assert reply == STEPS[prompts[i]][-1]["text"]
                assert (work / "calculator.py").read_text() == (BASIC, MORE, FIXED, FINAL)[i]
                assert state["completed"] == i + 1 and state["pending"] is None
                assert len(state["turn_usage"]) == i + 1 and state["turn_usage"][-1]["tokens"]["output_tokens"] > 0
    assert commands == [b["input"]["command"] for b in CALLS]
    assert any(e.get("delta", {}).get("type") == "text_delta" for e in events)
    items = transcript(h)
    assert [item["content"] for item in items if item["role"] == "user"] == prompts
    results = [item for item in items if item["role"] == "tool"]
    assert [item["tool_call_id"] for item in results] == [b["id"] for b in CALLS]
    assert "AssertionError" in results[2]["content"] and "[exit 1," in results[2]["content"]
    assert "checks passed" in results[3]["content"] and "error handling passed" in results[4]["content"]
    return results


def test_scripted_calculator_and_resume(tmp_path, peer):
    run(calculator(tmp_path, peer))
    history = json.loads((tmp_path / "peer.json").read_text())
    results = [m["message"]["content"][0] for m in history if isinstance(m["message"]["content"], list)
               and m["type"] == "user"]
    assert [r["is_error"] for r in results] == [False, False, True, False, False]
    assert "error handling passed" in results[-1]["content"][0]["text"]


@pytest.mark.parametrize("change", ["transcript", "native", "model"])
def test_divergence_stops_before_a_new_query(tmp_path, peer, change):
    h = project(tmp_path)

    async def scenario():
        async with Bridge(Agent(h), authorize=allowed).connect(cli_path=peer) as bridge:
            await bridge.submit(next(iter(STEPS)))
        paths = {"transcript": h / "transcript.json", "native": tmp_path / "peer.json", "model": h / "config.json"}
        path = paths[change]
        path.write_text(path.read_text().replace("Create a Python", "Rewrite a Python").replace("sonnet", "haiku"))
        with pytest.raises(SessionError, match="original session"):
            async with Bridge(Agent(h), authorize=allowed).connect(cli_path=peer):
                pytest.fail("continued a divergent session")

    run(scenario())


async def interrupt_pending(tmp_path, cli):
    h = project(tmp_path)
    agent = Agent(h)
    checked = []
    agent.pre_bash_hook = checked.append
    waiting = threading.Event()

    class Gate:
        def wait(self, seconds):
            waiting.set()
            return threading.Event().wait(seconds)

    agent.tools_gate = Gate()
    async with Bridge(agent, authorize=allowed).connect(cli_path=cli) as bridge:
        task = asyncio.create_task(bridge.submit(next(iter(STEPS))))
        assert await asyncio.to_thread(waiting.wait, 15)
        await bridge.cancel()
        with pytest.raises(SessionError, match="interrupted"):
            await task
    before = transcript(h)
    with pytest.raises(SessionError, match="interrupted"):
        async with Bridge(Agent(h), authorize=allowed).connect(cli_path=cli):
            pytest.fail("resumed an interrupted tool")
    assert not checked and not (tmp_path / "work/calculator.py").exists()
    assert before == transcript(h) and agent.meta["bash_calls"] == 0


def test_scripted_interrupt(tmp_path, peer):
    run(interrupt_pending(tmp_path, peer))


@pytest.fixture
def native(isolated):
    path = os.getenv("FREEHAND_TEST_CLAUDE_CLI")
    if not path:
        pytest.skip("Set FREEHAND_TEST_CLAUDE_CLI to the absolute path of the official Claude executable")
    assert Path(path).is_absolute() and os.access(path, os.X_OK)
    return path


def test_native_initialization(tmp_path, native):
    async def probe():
        async with Bridge(Agent(project(tmp_path))).connect(cli_path=native) as bridge:
            assert "sonnet" in bridge.models
            info = await bridge.client.get_mcp_status()
            server, = [s for s in info["mcpServers"] if s["name"] == "freehand"]
            assert server["status"] == "connected"
            assert [tool["name"] for tool in server["tools"]] == ["bash"]

    run(probe())


@pytest.fixture
def gateway(native, monkeypatch, request):
    from claude_gateway import Gateway

    pause = request.param == "stream"
    blocks = [text("Partial answer")] if pause else [b for steps in STEPS.values() for b in steps]
    server = Gateway(blocks, pause=pause)
    try:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        yield server
    finally:
        server.close()


def content(block):
    if isinstance(block, str):
        return block
    return "".join(part.get("text", "") for part in block if part["type"] == "text")


@pytest.mark.parametrize("gateway", ["calculator"], indirect=True)
def test_native_calculator_and_resume(tmp_path, native, gateway):
    results = asyncio.run(asyncio.wait_for(calculator(tmp_path, native), 90))
    requests = gateway.requests
    agent = Agent(tmp_path / "session")
    agent.start()
    assert len(requests) == 9
    for body in requests:
        assert agent.prompt in content(body["system"])
        tool, = body["tools"]
        assert tool["name"] == TOOL and tool["input_schema"] == agent.tools[0]["parameters"]
    # Each call must be followed by the actual command output in the next request, including the failed test.
    for index, result in zip([1, 3, 5, 6, 8], results):
        messages = requests[index]["messages"]
        call, = [b for b in messages[-2]["content"] if b["type"] == "tool_use"]
        response, = [b for b in messages[-1]["content"] if b["type"] == "tool_result"]
        assert response["tool_use_id"] == call["id"] == result["tool_call_id"]
        assert result["content"] in content(response["content"])
    history = requests[7]["messages"]
    prompts = [content(m["content"]) for m in history if m["role"] == "user"]
    for prompt in STEPS:
        assert sum(prompt in message for message in prompts) == 1
    assert [b["id"] for m in history if m["role"] == "assistant"
            for b in m["content"] if b["type"] == "tool_use"] == [c["id"] for c in CALLS[:4]]


@pytest.mark.parametrize("gateway", ["pending"], indirect=True)
def test_native_interrupt_pending(tmp_path, native, gateway):
    run(interrupt_pending(tmp_path, native))
    assert len(gateway.requests) == 1


@pytest.mark.parametrize("gateway", ["stream"], indirect=True)
def test_native_interrupt_stream(tmp_path, native, gateway):
    async def scenario():
        agent = Agent(project(tmp_path))
        started = asyncio.Event()

        def notify(event):
            if event.get("delta", {}).get("type") == "text_delta":
                started.set()

        async with Bridge(agent, notify=notify).connect(cli_path=native) as bridge:
            task = asyncio.create_task(bridge.submit("Stream a short answer."))
            try:
                await asyncio.wait_for(started.wait(), 15)
                await bridge.cancel()
                with pytest.raises(SessionError, match="interrupted"):
                    await task
            finally:
                gateway.release.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        assert agent.meta["bash_calls"] == 0 and bridge.session.state["completed"] == 0

    run(scenario())
    assert len(gateway.requests) == 1


def test_hook_denial_reaches_the_sdk_without_execution(tmp_path, peer):
    h = project(tmp_path)
    agent = Agent(h)
    agent.pre_bash_hook = lambda command: "blocked in test"

    async def scenario():
        async with Bridge(agent, authorize=allowed).connect(cli_path=peer) as bridge:
            await bridge.submit(next(iter(STEPS)))

    run(scenario())
    messages = json.loads((tmp_path / "peer.json").read_text())
    result = messages[-2]["message"]["content"][0]
    assert result["is_error"] and "blocked in test" in result["content"][0]["text"]
    assert agent.meta["bash_calls"] == 0 and not (tmp_path / "work/calculator.py").exists()


@pytest.mark.parametrize("change", ["sandbox", "login", "mode"])
def test_unresolved_policy_or_authentication_stops_before_prompt(tmp_path, peer, isolated, monkeypatch, change):
    original = isolated.ClaudeSDKClient.get_server_info

    async def info(client):
        result = await original(client)
        result.update({"sandbox": {"sandbox_enabled": True}, "login": {"account": {}},
                       "mode": {"current_permission_mode": "plan"}}[change])
        return result

    monkeypatch.setattr(isolated.ClaudeSDKClient, "get_server_info", info)
    agent = Agent(project(tmp_path))

    async def scenario():
        with pytest.raises(SessionError, match="sandbox|authentication"):
            async with Bridge(agent, authorize=allowed).connect(cli_path=peer):
                pytest.fail("unresolved policy or login accepted")

    run(scenario())
    assert agent.meta["turn"] == 0 and not (tmp_path / "peer.json").exists()


def test_no_execution_without_both_permission_and_matching_tool_id(tmp_path):
    agent = Agent(project(tmp_path))
    agent.start()
    bridge = Bridge(agent, authorize=allowed)
    bridge.session = Session(agent, {})
    bridge.session.begin("test")
    bridge.running = bridge.initialized = True
    args = CALLS[0]["input"]
    bridge.session.reserve("one", args)
    bridge.pending = ("one", bridge.session.state["pending"]["input"])
    assert asyncio.run(bridge.handoff(args))["is_error"]
    assert not (tmp_path / "work/calculator.py").exists()
