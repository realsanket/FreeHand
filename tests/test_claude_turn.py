"""Claude through the Claude Code runtime, one reply at a time: the `claude_agent` setting (docs/claude-agent.md).

The first tests need nothing but this repository. The rest drive the official claude executable against a scripted
Messages API on this machine, with a synthetic key. They need the Claude Agent SDK that has single_inference() and
are skipped without it:

    FREEHAND_TEST_CLAUDE_CLI="$(command -v claude)" uv run --with-editable ../claude-agent-sdk-python \
        pytest -q tests/test_claude_turn.py
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from fake_providers import FakeAnthropic, text, thinking, tool_use
from fakes import make_session, transcript
from freehand import claude_turn as adapter, session as sessions
from freehand.runtime import claude_turn, compaction, providers
from freehand.runtime.agent import DEFAULT_CONFIG, Agent, Cancelled
from freehand.runtime.claude_turn import Bridge, ClaudeTurn, ClaudeTurnError

PREFIX = f"mcp__{adapter.SERVER}__"
IDENTITY = "You are a Claude agent, built on Anthropic's Claude Agent SDK."
# What Claude Code itself says to a model after a cut-off reply, a refusal or an overflow. None of it may ever be sent.
NATIVE_FOLLOW_UPS = ("Output token limit hit", "safety classifier", "compaction retry", "Continue from where you left")
OVERLOADED = ("error", 529, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
TOO_LONG = ("error", 400, {"type": "error", "error": {"type": "invalid_request_error",
                                                      "message": "prompt is too long: 250000 tokens > 200000 maximum"}})


def bash(number, command):
    return tool_use(PREFIX + "bash", number, command=command)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("POSIX test commands")
    for key in list(os.environ):
        if key not in ("TMPDIR", "LANG", "FREEHAND_TEST_CLAUDE_CLI"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.defpath)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "freehand-home"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-" + secrets.token_hex(24))
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", str(tmp_path / "no-claude-here"))
    (tmp_path / "config").mkdir()             # the person's own Claude Code: nothing may read or write it


def new_agent(tmp_path, url="http://127.0.0.1:1", **config):
    h = make_session(tmp_path, url, provider="anthropic", api_key_env="ANTHROPIC_API_KEY",
                     **{"model": "claude-sonnet-5-5", "shell_environment_policy": {"inherit": "core"},
                        "claude_agent": True, **config})
    agent = Agent(h)
    agent.start()
    agent._sleep = lambda seconds: None
    return agent, h


def via(agent):
    """What the anthropic provider sends through while claude_agent is set."""
    return agent.provider.claude_agent()


class StubBridge:
    """Stands in for the adapter process: each entry is a reply, or an exception to raise."""

    def __init__(self, *outcomes):
        self.outcomes, self.bodies = list(outcomes), []

    def request(self, operation, data, *, timeout, notify, check):
        self.bodies.append(copy.deepcopy(data))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        notify({"event": "response.output_text.delta", "data": {"delta": "streamed"}})
        return {"content": outcome, "model": data["model"], "usage": {"input_tokens": 7, "output_tokens": 3},
                "stop_reason": "tool_use" if any(b["type"] == "tool_use" for b in outcome) else "end_turn"}

    def close(self):
        pass


# ---- needs nothing but this repository ------------------------------------------------------------------------- #

def test_it_is_a_setting_of_the_anthropic_provider(isolated, tmp_path):
    assert DEFAULT_CONFIG["claude_agent"] is False and "claude_agent" in sessions.USER_SETTINGS
    assert set(providers.PROVIDERS) == {"openai-responses", "openai-chat", "anthropic", "copilot"}
    agent, _ = new_agent(tmp_path)
    assert type(agent.provider) is providers.Anthropic and type(via(agent)) is ClaudeTurn
    assert via(agent).name == "anthropic"          # the same transcript format, prices and model list
    # Off, the provider never touches it.
    other, _ = new_agent(tmp_path / "off", claude_agent=False)
    other.items.append(other.provider.user([{"type": "input_text", "text": "hi"}]))
    with pytest.raises(Exception) as failure:
        other.provider.send(other, "key", "api_key")
    assert not isinstance(failure.value, ClaudeTurnError) and other.provider._claude_agent is None


def test_the_persons_setting_reaches_new_sessions(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"provider": "anthropic", "claude_agent": True}))
    assert sessions.new_config(tmp_path, interactive=True)["claude_agent"] is True
    (tmp_path / "config.json").write_text(json.dumps({"provider": "anthropic"}))
    assert "claude_agent" not in sessions.new_config(tmp_path, interactive=True)      # the default, off, applies


@pytest.mark.parametrize("token,kind", [(None, "none"), ("", "api_key"), ("ya29.token", "google"),
                                        ("plan-token", "chatgpt")])
def test_only_an_api_key_is_ever_given_to_claude_code(isolated, tmp_path, monkeypatch, token, kind):
    agent, _ = new_agent(tmp_path)
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "hi"}]))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, token, kind)
    assert failure.value.status == 401 and "no Claude sign-in is read or offered" in failure.value.body
    assert "No key was found in ANTHROPIC_API_KEY." in failure.value.body and via(agent).bridge is None
    # Freehand sends a key to another address only when the config names it; then there is no variable to point at.
    agent.cfg["api_key_env"] = None
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, None, "none")
    assert failure.value.status == 401 and "No key was found" not in failure.value.body


def test_the_adapter_gets_none_of_the_persons_claude_configuration(isolated, monkeypatch):
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "ANTHROPIC_MODEL",
                 "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.setenv(name, "theirs")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    env = claude_turn.adapter_env()
    assert not [name for name in env if name.startswith(("ANTHROPIC_", "CLAUDE_", "AWS_BEARER"))]
    assert env["HTTPS_PROXY"] == "http://proxy.invalid:3128" and env["FREEHAND_CLAUDE_CLI"] and env["HOME"]
    assert claude_turn.config_dir() == str(Path(os.environ["FREEHAND_HOME"]) / "claude-agent")
    assert os.stat(claude_turn.config_dir()).st_mode & 0o077 == 0


def test_the_adapter_process_says_what_is_missing(isolated):
    done = subprocess.run([sys.executable, "-m", "freehand.claude_turn"], input='{"operation": "nothing"}\n',
                          capture_output=True, text=True, timeout=60)
    answer = json.loads(done.stdout)
    assert answer["error"] in (claude_turn.INSTALL, "Unknown Claude Code adapter operation.")
    assert "result" not in answer


def test_the_request_is_the_anthropic_providers_own(isolated, tmp_path):
    agent, h = new_agent(tmp_path, model="claude-opus-5-5", reasoning_effort="high")
    stub = via(agent).bridge = StubBridge([tool_use("bash", 1, command="echo hi")], [text("done")])
    seen, traced = [], []
    agent._on_stream = lambda name, data: seen.append((name, data))
    sending = agent.sending
    agent.sending = lambda body, key, points=None: (traced.append(copy.deepcopy(body)), sending(body, key, points))
    assert agent.submit("Say hi.") == ("replied", "done")
    # The key, the address and Freehand's own configuration directory travel beside the request, never in it.
    key = os.environ["ANTHROPIC_API_KEY"]
    assert [{name: body.pop(name) for name in ("key", "api_base", "config_dir")} for body in stub.bodies] == [
        {"key": key, "api_base": "http://127.0.0.1:1", "config_dir": str(tmp_path / "freehand-home" / "claude-agent")}
    ] * 2
    assert traced == stub.bodies
    assert not [path for path in tmp_path.rglob("*") if path.is_file() and key in path.read_text(errors="ignore")]
    first, second = stub.bodies
    tools = providers.Anthropic().tools(agent.tools)
    assert first == {"model": "claude-opus-5-5", "system": agent.prompt, "max_tokens": providers.MAX_TOKENS,
                     "thinking": {"type": "adaptive"}, "effort": "high", "workdir": str(tmp_path / "work"),
                     "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hi."}]}],
                     "tools": [{"name": t["name"], "description": t["description"],
                                "input_schema": t["input_schema"]} for t in tools]}
    assert [t["name"] for t in first["tools"]] == ["bash"]
    # This model takes a system message after tool results. Claude Code takes none from a conversation, so the note
    # goes as user text, and the transcript keeps it as Freehand wrote it.
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user", "user"]
    assert second["messages"][-1] == {"role": "user", "content": transcript(h)[3]["content"]}
    assert str(transcript(h)[3]["content"]).startswith("[harness] turn 1")
    assert [i["role"] for i in transcript(h)][:5] == ["user", "assistant", "user", "system", "assistant"]
    assert ("response.output_text.delta", {"delta": "streamed"}) in seen
    assert agent.meta["model_calls"] == 2 and agent.meta["input_tokens"] == 14 and agent.meta["output_tokens"] == 6
    assert agent._last_wire is None           # nothing for a prompt-cache keep-alive to resend


@pytest.mark.parametrize("setting,value", [("request_extra", {"temperature": 0}), ("parallel_tool_calls", False),
                                           ("gateway", "litellm"), ("auth", "google")])
def test_settings_claude_code_cannot_apply_are_refused(isolated, tmp_path, setting, value):
    agent, _ = new_agent(tmp_path)
    stub = via(agent).bridge = StubBridge([text("never")])
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "hi"}]))
    agent.cfg[setting] = value
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, "key", "api_key")
    assert failure.value.status == 400 and setting in failure.value.body and stub.bodies == []


def test_tool_results_with_nothing_after_them_are_refused(isolated, tmp_path):
    # Claude Code would put a line of its own after them, and the transcript would not hold what the model read.
    agent, h = new_agent(tmp_path, status_line=False)
    stub = via(agent).bridge = StubBridge([tool_use("bash", 1, command="echo hi")], [text("never")])
    status, _ = agent.submit("Say hi.")
    assert status != "replied" and len(stub.bodies) == 1
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, "key", "api_key")
    assert failure.value.body == claude_turn.RESULTS_LAST and len(stub.bodies) == 1
    assert transcript(h)[-1]["content"][0]["type"] == "tool_result"


def test_failures_follow_freehands_retry_rules(isolated, tmp_path):
    agent, _ = new_agent(tmp_path)
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "hi"}]))

    def fails(error):
        via(agent).bridge = StubBridge(error)
        return pytest.raises(type(error) if not isinstance(error, ClaudeTurnError) else Exception)

    with fails(ClaudeTurnError("Overloaded", 529)) as failure:
        agent.provider.send(agent, "key", "api_key")
    assert isinstance(failure.value, providers.HTTPStatusError) and failure.value.status == 529
    with fails(ClaudeTurnError("The Claude Code adapter stopped.", 0)) as failure:
        agent.provider.send(agent, "key", "api_key")
    assert type(failure.value) is providers.StreamInterrupted        # no answer at all: Freehand may try again
    with fails(ClaudeTurnError("Claude Code went beyond one model request")) as failure:
        agent.provider.send(agent, "key", "api_key")
    assert failure.value.status == 400                               # a status Freehand never retries
    # A 5xx is tried again by Freehand's request loop, a boundary violation is not.
    agent.cfg["request_max_retries"] = 2
    stub = via(agent).bridge = StubBridge(ClaudeTurnError("Overloaded", 529), ClaudeTurnError("Overloaded", 529),
                                              [text("recovered")])
    assert agent.run_turn(interactive=True) == ("replied", "recovered") and len(stub.bodies) == 3
    stub = via(agent).bridge = StubBridge(ClaudeTurnError("Claude Code ran a host tool itself"), [text("never")])
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "again"}]))
    status, summary = agent.run_turn(interactive=True)
    assert status == "error" and "ran a host tool" in summary and len(stub.bodies) == 1


FAKE_ADAPTER = r'''
import json, subprocess, sys, time
for line in sys.stdin:
    request = json.loads(line)
    mode = request["mode"]
    if mode == "hang":
        child = subprocess.Popen(["sleep", "600"])      # as Claude Code is the adapter's child
        open(request["pids"], "w").write(str(child.pid))
        print(json.dumps({"event": "response.output_text.delta", "data": {"delta": "par"}}), flush=True)
        time.sleep(600)
    elif mode == "die":
        sys.exit(3)
    elif mode == "refuse":
        print(json.dumps({"error": "Overloaded", "status": 529}), flush=True)
    else:
        print(json.dumps({"event": "response.output_text.delta", "data": {"delta": "hi"}}), flush=True)
        print(json.dumps({"result": {"echo": mode}}), flush=True)
'''


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def fake_adapter(isolated, tmp_path, monkeypatch):
    script = tmp_path / "fake_adapter.py"
    script.write_text(FAKE_ADAPTER)
    monkeypatch.setattr(claude_turn.pylaunch, "module_command", lambda module, python=None: [python, str(script)])
    bridge = Bridge()
    yield bridge
    bridge.close()


def test_bridge_keeps_a_healthy_adapter_and_replaces_a_lost_one(fake_adapter):
    events = []
    assert fake_adapter.request("call", {"mode": "one"}, notify=events.append) == {"echo": "one"}
    assert events == [{"event": "response.output_text.delta", "data": {"delta": "hi"}}]
    first = fake_adapter.process.pid
    with pytest.raises(ClaudeTurnError, match="Overloaded") as failure:
        fake_adapter.request("call", {"mode": "refuse"})
    assert failure.value.status == 529 and fake_adapter.process.pid == first     # an orderly error: still usable
    with pytest.raises(ClaudeTurnError, match="adapter stopped") as failure:
        fake_adapter.request("call", {"mode": "die"})
    assert failure.value.status == 0 and fake_adapter.process is None
    assert fake_adapter.request("call", {"mode": "two"}) == {"echo": "two"}
    assert fake_adapter.process.pid != first


def test_stopping_a_call_stops_the_adapter_and_what_it_started(fake_adapter, tmp_path):
    pids = tmp_path / "child.pid"
    started = []

    def check():
        if started:
            raise Cancelled()

    with pytest.raises(Cancelled):
        fake_adapter.request("call", {"mode": "hang", "pids": str(pids)}, notify=started.append, check=check)
    assert fake_adapter.process is None
    child = int(pids.read_text())
    deadline = time.monotonic() + 5
    while alive(child) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not alive(child)
    with pytest.raises(ClaudeTurnError, match="timed out"):
        fake_adapter.request("call", {"mode": "hang", "pids": str(pids)}, timeout=0.3,
                             notify=lambda message: time.sleep(0.4))
    assert fake_adapter.process is None
    assert fake_adapter.request("call", {"mode": "after"}) == {"echo": "after"}


def test_adapter_stream_names_are_the_anthropic_providers():
    events = [
        {"type": "message_start", "message": {"id": "msg_1"}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "c2ln"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "t", "name": "bash"}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"}]
    ours, theirs, kinds = [], [], {}
    display = SimpleNamespace(_on_stream=lambda name, data: theirs.append({"event": name, "data": data}),
                              _check_cancel=lambda: None)
    relay = adapter.relay(ours.append)

    def as_object(value):
        return SimpleNamespace(**{k: as_object(v) for k, v in value.items()}) if isinstance(value, dict) else value

    for event in events:
        relay(event)
        providers.Anthropic.relay(display, as_object(event), kinds)
    assert ours == theirs and len(ours) == 7


def fake_sdk(outcome):
    class SingleInferenceError(Exception):
        def __init__(self, message, status=None):
            super().__init__(message)
            self.status = status

    class InferenceBoundaryError(SingleInferenceError):
        pass

    calls = []

    async def single_inference(messages, **kwargs):
        calls.append((messages, kwargs))
        result = outcome(SimpleNamespace(SingleInferenceError=SingleInferenceError,
                                         InferenceBoundaryError=InferenceBoundaryError))
        if isinstance(result, Exception):
            raise result
        return result

    return SimpleNamespace(SingleInferenceError=SingleInferenceError, InferenceBoundaryError=InferenceBoundaryError,
                           HostTool=lambda name, description, schema: (name, description, schema), calls=calls,
                           ClaudeAgentOptions=lambda **options: options, single_inference=single_inference)


REQUEST = {"model": "claude-opus-5-5", "system": "SYSTEM", "messages": [{"role": "user", "content": "hi"}],
           "tools": [{"name": "bash", "description": "Run it.", "input_schema": {"type": "object"}}],
           "max_tokens": 4096, "thinking": {"type": "adaptive"}, "effort": "xhigh", "workdir": None,
           "key": "sk-ant-test-key", "api_base": None, "config_dir": "/freehand-home/claude-agent"}


def test_adapter_options_carry_freehands_settings(isolated, monkeypatch):
    reply = SimpleNamespace(content=[{"type": "text", "text": "ok"}], stop_reason="end_turn", model="m",
                            usage={"input_tokens": 1}, result_subtype="success", appended_text=None)
    sdk = fake_sdk(lambda errors: reply)
    assert asyncio.run(adapter.call(sdk, REQUEST, lambda message: None)) == {
        "content": reply.content, "stop_reason": "end_turn", "usage": reply.usage, "model": "m", "ended": "success"}
    (messages, sent), = sdk.calls
    assert messages == REQUEST["messages"] and sent["server_name"] == adapter.SERVER
    assert sent["tools"] == [("bash", "Run it.", {"type": "object"})]
    env = {"ANTHROPIC_API_KEY": "sk-ant-test-key", "CLAUDE_CONFIG_DIR": "/freehand-home/claude-agent",
           "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"}
    assert sent["options"] == {
        "cli_path": os.environ["FREEHAND_CLAUDE_CLI"], "cwd": os.getcwd(), "model": "claude-opus-5-5",
        "system_prompt": "SYSTEM", "thinking": {"type": "adaptive"}, "effort": "xhigh", "extra_args": {"bare": None},
        "env": {**env, "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"}}
    summarized = adapter.options(sdk, {**REQUEST, "thinking": {"type": "adaptive", "display": "summarized"},
                                       "api_base": "http://127.0.0.1:4000"})
    assert summarized["thinking"] == {"type": "adaptive", "display": "summarized"}
    # That display is a pre-release field, so those stay on; another address is named only when Freehand has one.
    assert summarized["env"] == {**env, "ANTHROPIC_BASE_URL": "http://127.0.0.1:4000"}
    for thinking_off in (None, {"type": "disabled"}):
        off = adapter.options(sdk, {**REQUEST, "thinking": thinking_off, "effort": None})
        # Unset, Claude Code would turn a thinking budget of its own on. Bare mode is not a choice.
        assert off["thinking"] == {"type": "disabled"} and off["effort"] is None
        assert off["extra_args"] == {"bare": None}
    monkeypatch.delenv("FREEHAND_CLAUDE_CLI")
    monkeypatch.setattr(adapter.shutil, "which", lambda name: "/opt/claude/bin/claude" if name == "claude" else None)
    assert adapter.options(sdk, REQUEST)["cli_path"] == "/opt/claude/bin/claude"
    monkeypatch.setattr(adapter.shutil, "which", lambda name: None)
    with pytest.raises(ClaudeTurnError, match="claude executable was not found"):
        adapter.options(sdk, REQUEST)


@pytest.mark.parametrize("outcome,status,says", [
    (lambda e: e.InferenceBoundaryError("Claude Code started 2 model requests, not one"), 400, "beyond one model"),
    (lambda e: e.SingleInferenceError("the model request did not complete: Overloaded", status=529), 529, "Overload"),
    (lambda e: e.SingleInferenceError("Claude Code ended without a result"), 0, "without a result"),
    (lambda e: ValueError("tool call 'toolu_1' has no result"), 400, "cannot be given this conversation unchanged"),
    (lambda e: SimpleNamespace(appended_text="Continue from where you left off.", content=[]), 400, "text of its own"),
])
def test_adapter_discards_what_is_not_one_reply_to_this_conversation(isolated, outcome, status, says):
    with pytest.raises(ClaudeTurnError, match=says) as failure:
        asyncio.run(adapter.call(fake_sdk(outcome), REQUEST, lambda message: None))
    assert failure.value.status == status


# ---- claude_agent "sign_in": Claude Code's own sign-in, off unless the person turns it on ----------------------- #

def signing_in(tmp_path, monkeypatch, switch="1", **config):
    """A session set to Claude Code's own sign-in, at Anthropic's own address, with or without the person's switch."""
    if switch is not None:
        monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, switch)
    agent, _ = new_agent(tmp_path, **{"claude_agent": "sign_in", **config})
    agent.cfg["api_base"] = config.get("api_base")
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "hi"}]))
    return agent


@pytest.mark.parametrize("switch", [None, "", "0", "true", "yes"])
def test_the_sign_in_route_is_off_until_the_person_turns_it_on(isolated, tmp_path, monkeypatch, switch):
    agent = signing_in(tmp_path, monkeypatch, switch)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))
    # With a key at hand or without: a route that is off is an error, never a reason to use the key.
    for token, kind in ((os.environ["ANTHROPIC_API_KEY"], "api_key"), (None, "none")):
        with pytest.raises(providers.HTTPStatusError) as failure:
            agent.provider.send(agent, token, kind)
        assert failure.value.status == 400 and failure.value.body == claude_turn.SIGN_IN_OFF
        assert "no API key is used in its place" in failure.value.body
    assert via(agent).bridge is None and DEFAULT_CONFIG["claude_agent"] is False


def test_freehands_own_check_before_a_session_follows_the_route(isolated, monkeypatch):
    cfg = {"provider": "anthropic", "claude_agent": "sign_in"}
    # Off: said before anything starts, with a key in the shell or without.
    assert sessions.credentials_problem(cfg) == claude_turn.SIGN_IN_OFF
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert sessions.credentials_problem(cfg) == claude_turn.SIGN_IN_OFF
    # On: no key is asked for, since none is used. Claude Code is asked about its sign-in before each request.
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    assert sessions.credentials_problem(cfg) is None
    # The key route and the direct provider still need their key.
    for route in (True, False):
        assert "No Anthropic API key" in sessions.credentials_problem({"provider": "anthropic", "claude_agent": route})


@pytest.mark.parametrize("value", ["signin", "sign-in", "subscription", "oauth", 1, "true", ["sign_in"]])
def test_a_setting_that_names_no_route_sends_nothing(isolated, tmp_path, monkeypatch, value):
    # A misspelt "sign_in" must not quietly become the API key route, which is a different bill.
    agent = signing_in(tmp_path, monkeypatch, claude_agent=value)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, os.environ["ANTHROPIC_API_KEY"], "api_key")
    assert failure.value.status == 400 and "is neither, so nothing was sent" in failure.value.body
    assert via(agent).bridge is None


def test_the_sign_in_route_gives_claude_code_no_key_and_no_address(isolated, tmp_path, monkeypatch):
    agent = signing_in(tmp_path, monkeypatch)
    stub = via(agent).bridge = StubBridge([text("ok")], [text("ok")])
    key = os.environ["ANTHROPIC_API_KEY"]
    for token, kind in ((key, "api_key"), (None, "none")):          # Freehand found a key, or found none
        agent.provider.send(agent, token, kind)
    for sent in stub.bodies:
        connection = {name: sent[name] for name in sent if name not in via(agent).body(agent)}
        assert connection == {"sign_in": True, "claude_config_dir": os.environ["CLAUDE_CONFIG_DIR"]}
        assert key not in json.dumps(sent)
    # Freehand's own Claude Code directory belongs to the key route; this one does not make it.
    assert not (Path(os.environ["FREEHAND_HOME"]) / "claude-agent").exists()
    monkeypatch.delenv("CLAUDE_CONFIG_DIR")                          # their Claude Code is where it is by default
    stub.outcomes.append([text("ok")])
    agent.provider.send(agent, None, "none")
    assert stub.bodies[-1]["claude_config_dir"] is None


def test_a_sign_in_is_never_sent_to_another_address(isolated, tmp_path, monkeypatch):
    agent = signing_in(tmp_path, monkeypatch, api_base="http://127.0.0.1:4000")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, None, "none")
    assert failure.value.status == 400 and failure.value.body == claude_turn.SIGN_IN_ADDRESS
    assert via(agent).bridge is None
    agent.cfg["api_base"] = providers.Anthropic.api_base + "/"       # Anthropic's own, however it is written
    stub = via(agent).bridge = StubBridge([text("ok")])
    agent.provider.send(agent, None, "none")
    assert stub.bodies[0]["sign_in"] is True and "api_base" not in stub.bodies[0]


def test_a_refused_sign_in_is_not_reported_as_a_key_problem(isolated, tmp_path, monkeypatch):
    agent = signing_in(tmp_path, monkeypatch)
    via(agent).bridge = StubBridge(ClaudeTurnError("OAuth token has expired.", 401))
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, None, "none")
    assert failure.value.status == 400 and "claude auth login" in failure.value.body
    assert "OAuth token has expired." in failure.value.body and "No API key is used" in failure.value.body
    # Not a 401 to Freehand, whose words for one are about the key in $ANTHROPIC_API_KEY.
    assert "ANTHROPIC_API_KEY" not in failure.value.body
    # On the key route a 401 is still Freehand's to explain.
    other, _ = new_agent(tmp_path / "key")
    other.items.append(other.provider.user([{"type": "input_text", "text": "hi"}]))
    via(other).bridge = StubBridge(ClaudeTurnError("invalid x-api-key", 401))
    with pytest.raises(providers.HTTPStatusError) as failure:
        other.provider.send(other, "key", "api_key")
    assert failure.value.status == 401


class PlanBridge(StubBridge):
    def __init__(self, plan, *outcomes):
        super().__init__(*outcomes)
        self.plan = plan

    def request(self, operation, data, **how):
        return {**super().request(operation, data, **how), "plan": self.plan}


@pytest.mark.parametrize("plan,said", [
    ({"status": "allowed", "rateLimitType": "five_hour", "overageStatus": "rejected"}, False),
    ({"status": "allowed_warning", "rateLimitType": "seven_day", "isUsingOverage": False}, False),
    ({"status": "allowed", "rateLimitType": "five_hour", "isUsingOverage": True}, True),
    ({"status": "allowed", "rateLimitType": "overage"}, True),
    ({"status": "allowed", "overageInUse": True}, True),
    (None, False),
])
def test_extra_usage_beyond_the_plan_is_never_unsaid(isolated, tmp_path, monkeypatch, plan, said):
    agent = signing_in(tmp_path, monkeypatch)
    via(agent).bridge = PlanBridge(plan, [text("ok")])
    logged = []
    monkeypatch.setattr(agent, "log", logged.append)
    assert agent.provider.send(agent, None, "none")["output"] == [text("ok")]
    assert (claude_turn.EXTRA_USAGE in logged) is said


def signed_in_claude(tmp_path, status, name="claude-stub"):
    """An executable that answers `auth status --json` as a Claude Code with this sign-in would, and nothing else."""
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
STATUS, HERE = %r, %r
if sys.argv[1:] == ["auth", "status", "--json"]:
    with open(os.path.join(HERE, "status-environment.json"), "w") as out:
        json.dump(sorted(os.environ), out)
    sys.stdout.write(STATUS if isinstance(STATUS, str) else json.dumps(STATUS))
    sys.exit(0)
sys.exit(64)
''' % (status, str(tmp_path)))
    script.chmod(0o755)
    return str(script)


SUBSCRIBER = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty", "subscriptionType": "max",
              "email": "person@example.invalid", "orgName": "Their Organization"}
SIGNING_IN = {**{k: v for k, v in REQUEST.items() if k not in ("key", "api_base", "config_dir")}, "sign_in": True,
              "claude_config_dir": None}


def sign_in_sdk(reply):
    """A fake SDK whose single_inference() has the parameters the sign-in route needs."""
    sdk = fake_sdk(lambda errors: reply)
    calls = sdk.calls

    async def single_inference(messages, *, tools=(), options=None, server_name="host", on_stream_event=None,
                               prefix_tool_names=True, session_on_disk=False, announcements=None):
        calls.append((messages, {"options": options, "prefix_tool_names": prefix_tool_names,
                                 "session_on_disk": session_on_disk, "announcements": announcements}))
        return reply() if callable(reply) else reply
    sdk.single_inference = single_inference
    sdk.ClaudeAgentOptions = lambda **options: SimpleNamespace(**options)
    return sdk


def said(announcements=(), source="none", limits=()):
    return SimpleNamespace(content=[{"type": "text", "text": "ok"}], stop_reason="end_turn", model="m",
                           usage={"input_tokens": 1}, result_subtype="success", appended_text=None,
                           init={"apiKeySource": source}, rate_limits=list(limits), announcements=list(announcements))


def test_adapter_sign_in_options_name_no_credential(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    sdk = sign_in_sdk(said())
    made = adapter.options(sdk, SIGNING_IN)
    assert made.env == {**adapter.SIGN_IN_ENV, "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096",
                        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"}
    assert not [name for name in made.env if "KEY" in name or "TOKEN" in name.replace("MAX_OUTPUT_TOKENS", "")
                or "BASE_URL" in name]
    # Bare mode reads no sign-in, so this route cannot use it.
    assert made.extra_args == {} and made.system_prompt == "SYSTEM" and made.model == "claude-opus-5-5"
    theirs = adapter.options(sdk, {**SIGNING_IN, "claude_config_dir": "/their/claude"})
    assert theirs.env["CLAUDE_CONFIG_DIR"] == "/their/claude"
    # The key route is as it was.
    assert adapter.options(fake_sdk(lambda errors: None), REQUEST)["extra_args"] == {"bare": None}


def test_adapter_asks_claude_code_how_it_is_signed_in_and_sends_under_a_subscription_only(isolated, tmp_path,
                                                                                         monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"):         # as the adapter process is started
        monkeypatch.delenv(name)
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    limit = {"status": "allowed", "rateLimitType": "five_hour", "overageStatus": "rejected"}
    sdk = sign_in_sdk(said(limits=[{"status": "allowed_warning"}, limit]))
    request = {**SIGNING_IN, "claude_config_dir": str(tmp_path / "their-claude")}
    assert asyncio.run(adapter.call(sdk, request, lambda message: None)) == {
        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 1},
        "model": "m", "ended": "success", "plan": limit}
    (_, sent), = sdk.calls
    # A session file in Claude Code's own directory (no store, so the SDK copies no credential), Freehand's own tool
    # names, and Claude Code's notes about its surroundings carried from call to call.
    assert (sent["session_on_disk"], sent["prefix_tool_names"], sent["announcements"]) == (True, False, ())
    # The question was asked in the environment the call gets: their directory, and no credential of any kind.
    asked = json.loads((tmp_path / "status-environment.json").read_text())
    assert "CLAUDE_CONFIG_DIR" in asked and "CLAUDE_CODE_DISABLE_AUTO_MEMORY" in asked
    assert not [name for name in asked if name.startswith(("ANTHROPIC_", "AWS_")) or "OAUTH" in name]


@pytest.mark.parametrize("status", [
    {**SUBSCRIBER, "loggedIn": False, "authMethod": "none", "subscriptionType": None},
    {**SUBSCRIBER, "authMethod": "api_key"},                 # a key Claude Code found: API billing
    {**SUBSCRIBER, "authMethod": "api_key_helper"},
    {**SUBSCRIBER, "authMethod": "oauth_token"},             # a token in the environment, not the stored sign-in
    {**SUBSCRIBER, "authMethod": "third_party", "apiProvider": "bedrock"},
    {**SUBSCRIBER, "apiProvider": "vertex"},
    {**SUBSCRIBER, "subscriptionType": None},                # signed in, but not to a subscription plan
    {**SUBSCRIBER, "loggedIn": "yes"},
    ["not", "an", "object"], "not json at all", "",
])
def test_adapter_sends_nothing_unless_a_subscription_sign_in_is_reported(isolated, tmp_path, monkeypatch, status):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, status))
    sdk = sign_in_sdk(said())
    with pytest.raises(ClaudeTurnError) as failure:
        asyncio.run(adapter.call(sdk, SIGNING_IN, lambda message: None))
    assert sdk.calls == [] and failure.value.status == 400
    assert "Nothing was sent" in str(failure.value)
    # What Claude Code says about the account stays there.
    assert "example.invalid" not in str(failure.value) and "Their Organization" not in str(failure.value)


def test_adapter_sends_nothing_when_claude_code_cannot_be_asked(isolated, tmp_path, monkeypatch):
    sdk = sign_in_sdk(said())
    with pytest.raises(ClaudeTurnError, match="did not say how it is signed in"):     # FREEHAND_CLAUDE_CLI: no file
        asyncio.run(adapter.call(sdk, SIGNING_IN, lambda message: None))
    old = fake_sdk(lambda errors: said())                    # an SDK without the session-file way in
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    old.ClaudeAgentOptions = lambda **options: SimpleNamespace(**options)
    with pytest.raises(ClaudeTurnError) as failure:
        asyncio.run(adapter.call(old, SIGNING_IN, lambda message: None))
    assert str(failure.value) == adapter.OLD_SDK and sdk.calls == [] and old.calls == []
    assert not (tmp_path / "status-environment.json").exists()


@pytest.mark.parametrize("source", ["ANTHROPIC_API_KEY", "apiKeyHelper", "/login managed key", "oauth", None])
def test_adapter_discards_a_reply_that_the_sign_in_did_not_sign(isolated, tmp_path, monkeypatch, source):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    told = []
    with pytest.raises(ClaudeTurnError, match="not with its sign-in; the reply was discarded") as failure:
        asyncio.run(adapter.call(sign_in_sdk(said([{"after": 1, "digest": "d", "rows": []}], source)), SIGNING_IN,
                                 lambda message: None, told))
    assert failure.value.status == 400 and told == []


def test_adapter_keeps_claude_codes_announcements_in_memory_for_the_next_call(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    first = {"after": 1, "digest": "one", "rows": [{"type": "attachment"}]}
    later = {"after": 3, "digest": "three", "rows": [{"type": "attachment"}]}
    replies = [said([first]), said([first, later]), said([])]
    sdk = sign_in_sdk(lambda: replies.pop(0))
    told = []
    for _ in range(3):
        asyncio.run(adapter.call(sdk, SIGNING_IN, lambda message: None, told))
    assert [sent["announcements"] for _, sent in sdk.calls] == [(), (first,), (first, later)]
    # A call for another conversation (a summary, say) uses none and takes none away.
    assert told == [first, later]
    for number in range(20):
        adapter.remember(told, [{"after": number, "digest": str(number), "rows": []}])
    assert len(told) == adapter.TOLD and told[-1]["digest"] == "19"
    # The key route has no use for them.
    key_route = fake_sdk(lambda errors: said())
    asyncio.run(adapter.call(key_route, REQUEST, lambda message: None, told))
    assert set(key_route.calls[0][1]) == {"tools", "options", "server_name", "on_stream_event"}


# ---- the official claude executable against a scripted Messages API on this machine ----------------------------- #

@pytest.fixture
def native(isolated, monkeypatch):
    cli = os.getenv("FREEHAND_TEST_CLAUDE_CLI")
    if not cli:
        pytest.skip("Set FREEHAND_TEST_CLAUDE_CLI to the absolute path of the official Claude executable")
    sdk = pytest.importorskip("claude_agent_sdk")
    if not hasattr(sdk, "single_inference"):
        pytest.skip("Needs the Claude Agent SDK that has single_inference()")
    assert Path(cli).is_absolute() and os.access(cli, os.X_OK)
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", cli)


class Run:
    """A Freehand session with claude_agent set, whose model requests land on a scripted Messages API."""

    def __init__(self, tmp_path, monkeypatch, script, usage=None, **config):
        self.server = FakeAnthropic(script, usage)
        self.root = tmp_path
        self.asked: list[dict] = []
        self.agent, self.session = new_agent(tmp_path, self.server.url, **config)
        self.record(self.agent)

    def record(self, agent):
        sending = agent.sending

        def record(body, key, points=None):
            self.asked.append(copy.deepcopy(body))
            sending(body, key, points)
        agent.sending = record

    def reopened(self):
        """Another Freehand process on the same session folder."""
        self.agent.provider.close()
        self.agent = Agent(self.session)
        self.agent.start()
        self.agent._sleep = lambda seconds: None
        self.record(self.agent)
        return self.agent

    @property
    def requests(self):
        return self.server.requests

    def ran(self):
        log = self.root / "work" / "log.txt"
        return log.read_text().split() if log.exists() else []

    def close(self):
        self.agent.provider.close()
        self.server.close()


@pytest.fixture
def run(native, tmp_path, monkeypatch):
    runs = []

    def start(script, usage=None, **config):
        runs.append(Run(tmp_path, monkeypatch, script, usage, **config))
        return runs[-1]
    yield start
    for one in runs:
        one.close()


def conversation(messages, tools=()):
    """A request's conversation in one shape, whichever provider wrote it: without cache marks, with Freehand's name
    for each of its *tools*, and with user messages that follow one another read as the one turn the API makes of
    them (a note Freehand keeps as a system message is user text to Claude Code)."""
    out = []
    for message in messages:
        role = "user" if message["role"] == "system" else message["role"]
        content = message["content"]
        blocks = []
        for block in [{"type": "text", "text": content}] if isinstance(content, str) else content:
            block = {k: v for k, v in block.items() if k != "cache_control"}
            name = str(block.get("name"))
            if block["type"] == "tool_use" and name.startswith(PREFIX) and name[len(PREFIX):] in tools:
                block["name"] = name[len(PREFIX):]
            blocks.append(block)
        if out and out[-1]["role"] == role == "user":
            out[-1]["content"] += blocks
        else:
            out.append({"role": role, "content": blocks})
    return out


def check_requests(run, prompt=None):
    """Every request the service received is one Freehand asked for, with Freehand's prompt, tools and conversation."""
    assert len(run.requests) == len(run.asked)
    assert set(run.server.paths) <= {"/v1/messages?beta=true"}
    for request, body in zip(run.requests, run.asked):
        system = [block["text"] for block in request["system"]]
        assert system[0].startswith("x-anthropic-billing-header") and system[1:] == [IDENTITY, body["system"]]
        assert request["tools"] == [{**tool, "name": PREFIX + tool["name"]} for tool in body["tools"]]
        assert {message["role"] for message in request["messages"]} <= {"user", "assistant"}
        assert conversation(request["messages"], {tool["name"] for tool in body["tools"]}) == conversation(
            body["messages"])
        assert request["model"] == body["model"] and request["max_tokens"] == body["max_tokens"]
        assert "context_management" not in request and "tool_choice" not in request
        assert not any(phrase in json.dumps(request["messages"]) for phrase in NATIVE_FOLLOW_UPS)
    if prompt is not None:
        assert all(body["system"] == prompt for body in run.asked)


def nothing_left_behind(root):
    """No session of Claude Code's own and no sign-in file: the conversation exists in Freehand's transcript only.
    The person's own Claude Code directory is not touched at all."""
    own = root / "freehand-home" / "claude-agent"
    files = [p.relative_to(own).as_posix() for p in own.rglob("*") if p.is_file()]
    assert not [f for f in files if f.endswith(".jsonl") or "credentials" in f or f.startswith("projects/")]
    assert list((root / "config").iterdir()) == []


def test_freehand_runs_the_loop_and_every_tool(run):
    usage = {"input_tokens": 11, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 1000}
    one = run([[text("Checking."), bash(1, "echo one >> log.txt; echo one")],
               [thinking("two more", "c2lnbmF0dXJl"), bash(2, "echo a >> log.txt; echo a"),
                bash(3, "echo b >> log.txt; echo b")],
               [text("All done.")]], usage=usage, model="claude-haiku-4-5")
    assert one.agent.submit("Do the three things.") == ("replied", "All done.")
    # One request for each of Freehand's model calls, and each command ran once, in Freehand.
    assert len(one.requests) == one.agent.meta["model_calls"] == 3 and one.ran() == ["one", "a", "b"]
    check_requests(one, one.agent.prompt)
    assert [tool["name"] for tool in one.requests[0]["tools"]] == [PREFIX + "bash"]
    # Freehand sends a model that predates adaptive thinking no thinking field; Claude Code is told to keep it off.
    assert all(request["thinking"] == {"type": "disabled"} for request in one.requests)
    items = transcript(one.session)
    assert [(b["name"], b["id"]) for i in items if i["role"] == "assistant" for b in i["content"]
            if b["type"] == "tool_use"] == [("bash", "toolu_mcp__freehand__bash_1"),
                                            ("bash", "toolu_mcp__freehand__bash_2"),
                                            ("bash", "toolu_mcp__freehand__bash_3")]
    assert {"type": "thinking", "thinking": "two more", "signature": "c2lnbmF0dXJl"} in items[4]["content"]
    assert one.requests[2]["messages"][3]["content"][0]["signature"] == "c2lnbmF0dXJl"
    meta = one.agent.meta
    assert (meta["input_tokens"], meta["cached_tokens"], meta["cache_write_tokens"], meta["output_tokens"]) == (
        3 * 1211, 3 * 1000, 3 * 200, 3 * 40)
    assert meta["bash_calls"] == 3
    nothing_left_behind(one.root)


def test_a_model_with_adaptive_thinking_gets_freehands_settings(run):
    one = run([[bash(1, "echo one >> log.txt")], [text("Done.")], [text("Summed up.")]], model="claude-opus-5-5",
              reasoning_effort="high", max_output_tokens=20000)
    assert one.agent.submit("Do it.") == ("replied", "Done.")
    check_requests(one, one.agent.prompt)
    for request in one.requests:
        assert request["thinking"] == {"type": "adaptive"} and request["output_config"] == {"effort": "high"}
        assert request["max_tokens"] == 20000
    # The note after the tool result is a system message in the transcript; the model reads it as user text.
    assert transcript(one.session)[3]["role"] == "system"
    assert one.requests[1]["messages"][-1]["content"][-1]["text"].startswith("[harness] turn 1")
    one.agent.cfg["reasoning_summary"] = "auto"
    assert one.agent.submit("Sum up.") == ("replied", "Summed up.")
    assert one.requests[2]["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert one.requests[2]["output_config"] == {"effort": "high"}


def test_tools_freehand_does_not_have_are_run_by_nobody(run):
    one = run([[tool_use("Bash", 1, command="touch native.txt"), tool_use(PREFIX + "missing", 2, x=1),
                tool_use("Write", 3, file_path="written.txt", content="x")], [text("Understood.")]])
    assert one.agent.submit("Use your own tools.") == ("replied", "Understood.")
    assert len(one.requests) == 2 and list((one.root / "work").iterdir()) == []
    check_requests(one)
    results = [b for m in one.requests[1]["messages"] for b in m["content"] if b["type"] == "tool_result"]
    assert [b["content"] for b in results] == ["unknown tool Bash", f"unknown tool {PREFIX}missing",
                                               "unknown tool Write"]
    assert one.agent.meta["bash_calls"] == 0


@pytest.mark.parametrize("stop,status", [("max_tokens", "replied"), ("refusal", "stopped_refusal")])
def test_a_reply_that_did_not_finish_is_freehands_to_handle(run, stop, status):
    one = run([([text("Partly"), bash(1, "echo cut >> log.txt")], stop), [text("Finished.")]])
    assert one.agent.submit("Do it.")[0] == status
    # Claude Code would ask the model to go on by itself; here the only next request is Freehand's own, if any.
    assert len(one.requests) == (2 if stop == "max_tokens" else 1) and one.ran() == []
    check_requests(one)
    if stop == "max_tokens":
        assert "[harness] the model response was cut off" in json.dumps(one.requests[1]["messages"])


def test_freehand_decides_what_is_tried_again(run):
    one = run([OVERLOADED, OVERLOADED, [text("Recovered.")],
               ("error", 401, {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}})],
              request_max_retries=2)
    assert one.agent.submit("Hello.") == ("replied", "Recovered.")
    assert len(one.requests) == 3                 # one for each of Freehand's attempts: Claude Code retried nothing
    status, summary = one.agent.submit("Again.")
    assert status == "error" and "401" in summary and len(one.requests) == 4
    check_requests(one)


def test_an_overflow_is_compacted_by_freehand(run):
    one = run([[bash(1, "echo one >> log.txt")], [text("First answer.")], TOO_LONG, [text("SUMMARY OF THE WORK")],
               [text("After the summary.")]], compaction={"keep_recent_tokens": 10})
    assert one.agent.submit("Do the first thing. " + "It has a long description. " * 200) == (
        "replied", "First answer.")
    assert one.agent.submit("Go on.") == ("replied", "After the summary.")
    # The refused request, Freehand's own summary request, then the same turn again on the shorter history.
    assert len(one.requests) == 5 and one.ran() == ["one"]
    check_requests(one)
    summary, again = one.requests[3], one.requests[4]
    assert summary["system"][-1]["text"] == compaction.SYSTEM and summary["tools"] == []
    assert summary["max_tokens"] == 16384 and len(summary["messages"]) == 1
    kept = again["messages"][0]["content"][0]["text"]
    assert kept.startswith(compaction.PREFIX) and kept.endswith(f"SUMMARY OF THE WORK{compaction.SUFFIX}")
    assert transcript(one.session)[0]["content"][0]["text"].startswith(compaction.PREFIX)


def test_an_edited_transcript_is_what_the_model_gets(run):
    one = run([[bash(1, "echo one >> log.txt; printf 'SECRET%s' -OUTPUT")], [text("First.")], [text("Second.")]])
    assert one.agent.submit("Run it.") == ("replied", "First.")
    path = one.session / "transcript.json"
    saved = json.loads(path.read_text())
    saved["items"][2]["content"][0]["content"] = "[removed by the person]"
    saved["items"][0]["content"][0]["text"] = "Run it, quietly."
    path.write_text(json.dumps(saved))
    assert one.agent.submit("What did it print?") == ("replied", "Second.")
    check_requests(one)
    sent = json.dumps(one.requests[2]["messages"])
    assert "SECRET-OUTPUT" not in sent and "[removed by the person]" in sent and "Run it, quietly." in sent
    assert "SECRET-OUTPUT" in json.dumps(one.requests[1]["messages"]) and one.ran() == ["one"]


def test_a_lost_adapter_or_a_new_process_resumes_from_the_transcript(run):
    one = run([[bash(1, "echo one >> log.txt")], [text("First.")], [text("Second.")], [text("Third.")]])
    assert one.agent.submit("Run it.") == ("replied", "First.")
    lost = via(one.agent).bridge.process
    os.killpg(lost.pid, signal.SIGKILL)
    lost.wait(timeout=10)
    assert one.agent.submit("Still there?") == ("replied", "Second.")
    assert via(one.agent).bridge.process.pid != lost.pid
    again = one.reopened()
    assert again.submit("And now?") == ("replied", "Third.")
    # Nothing is replayed: the command ran once, and each call is one request that carries the whole history.
    assert len(one.requests) == 4 and one.ran() == ["one"]
    check_requests(one)
    assert [len(request["messages"]) for request in one.requests] == [1, 3, 5, 7]
    nothing_left_behind(one.root)


def test_stopping_during_a_reply_runs_nothing(run):
    arrived, release = threading.Event(), threading.Event()

    def held(body):
        arrived.set()
        release.wait(30)
        return [bash(1, "echo late >> log.txt")]

    one = run([held, [text("After the stop.")]])
    outcome = []

    def turn():
        try:
            outcome.append(one.agent.submit("Do it."))
        except Cancelled:
            outcome.append("cancelled")

    worker = threading.Thread(target=turn)
    worker.start()
    assert arrived.wait(60)
    adapter_process = via(one.agent).bridge.process
    one.agent.cancel()
    worker.join(30)
    release.set()
    assert outcome == ["cancelled"] and adapter_process.poll() is not None
    assert via(one.agent).bridge.process is None and one.ran() == []
    assert one.agent.submit("Hello again.") == ("replied", "After the stop.")
    assert len(one.requests) == 2 and one.ran() == []
    assert "echo late" not in json.dumps(one.requests[1]["messages"])


def test_stopping_during_a_command_does_not_run_it_again(run):
    one = run([[bash(1, "echo started >> log.txt; sleep 60; echo finished >> log.txt")], [text("Carried on.")]])
    outcome = []

    def turn():
        try:
            outcome.append(one.agent.submit("Run the slow thing."))
        except Cancelled:
            outcome.append("cancelled")

    worker = threading.Thread(target=turn)
    worker.start()
    deadline = time.monotonic() + 60
    while one.ran() != ["started"] and time.monotonic() < deadline:
        time.sleep(0.05)
    one.agent.cancel()
    worker.join(30)
    assert outcome == ["cancelled"] and one.ran() == ["started"]
    assert one.agent.submit("Carry on.") == ("replied", "Carried on.")
    # The call is in the history with the result Freehand gave it; it was not run a second time.
    assert len(one.requests) == 2 and one.ran() == ["started"]
    check_requests(one)
    results = [b for m in one.requests[1]["messages"] for b in m["content"] if b["type"] == "tool_result"]
    assert len(results) == 1 and results[0]["tool_use_id"] == "toolu_mcp__freehand__bash_1"


def test_the_persons_own_claude_code_is_left_alone(run, monkeypatch):
    theirs = Path(os.environ["CLAUDE_CONFIG_DIR"])
    (theirs / "CLAUDE.md").write_text("THEIR-MEMORY: always answer in French.\n")
    (theirs / "settings.json").write_text(json.dumps({"env": {"ANTHROPIC_MODEL": "their-model"}}))
    before = {path.name: path.read_bytes() for path in theirs.iterdir()}
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "their-sign-in-token")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "their-bearer-token")
    one = run([[bash(1, "echo one >> log.txt")], [text("Done.")]])
    assert one.agent.submit("Do it.") == ("replied", "Done.")
    check_requests(one, one.agent.prompt)
    for request, headers in zip(one.requests, one.server.headers):
        # The key Freehand resolved signs the request; no sign-in of theirs does, and none of their settings apply.
        assert headers["x-api-key"] == os.environ["ANTHROPIC_API_KEY"] and "authorization" not in headers
        assert "their-" not in json.dumps(headers) and "THEIR-MEMORY" not in json.dumps(request)
        assert request["model"] == "claude-sonnet-5-5"
    assert {path.name: path.read_bytes() for path in theirs.iterdir()} == before
    own = one.root / "freehand-home" / "claude-agent"
    assert own.is_dir() and not [p for p in own.rglob("*") if p.name.endswith(".jsonl")]


def test_the_history_moves_between_the_direct_provider_and_claude_code(run):
    one = run([[thinking("plan", "c2lnMQ=="), tool_use("bash", 1, command="echo direct >> log.txt")],
               [text("First, directly.")], [bash(2, "echo through >> log.txt")], [text("Second, through Claude Code.")],
               [text("Third, directly.")]], model="claude-opus-5-5")
    one.agent.cfg["claude_agent"] = False
    assert one.agent.submit("One.") == ("replied", "First, directly.")
    one.agent.cfg["claude_agent"] = True
    assert one.agent.submit("Two.") == ("replied", "Second, through Claude Code.")
    one.agent.cfg["claude_agent"] = False
    assert one.agent.submit("Three.") == ("replied", "Third, directly.")
    assert len(one.requests) == 5 and one.ran() == ["direct", "through"]
    # Both providers read and write the same transcript, so each request holds the same history however it was made:
    # the last direct request begins with exactly what the last request through Claude Code held.
    direct, via = one.requests[4], one.requests[3]
    assert isinstance(direct["system"], str) or len(direct["system"]) < 3      # no Claude Code blocks on this one
    assert [block["text"] for block in via["system"]][1:] == [IDENTITY, one.agent.prompt]
    shared = conversation(via["messages"], {"bash"})
    assert conversation(direct["messages"])[:len(shared)] == shared and len(shared) == 7
    assert shared[1]["content"][0] == {"type": "thinking", "thinking": "plan", "signature": "c2lnMQ=="}
    assert [b["name"] for i in transcript(one.session) if i["role"] == "assistant" for b in i["content"]
            if b["type"] == "tool_use"] == ["bash", "bash"]


# ---- claude_agent "sign_in" with the official executable ---------------------------------------------------------- #
#
# No test may use a real sign-in, so a wrapper plays a signed-in Claude Code: it answers `auth status` as one would,
# and starts the official executable with a made-up bearer token for the scripted API on this machine. To the runtime
# that is what a sign-in is (a bearer token, and no API key), and everything else is the real thing.

def wrapped_claude(root, url, status=SUBSCRIBER, credential="ANTHROPIC_AUTH_TOKEN"):
    script = root / "signed-in-claude"
    script.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
STATUS, HERE, REAL, URL, CREDENTIAL = %r, %r, %r, %r, %r
if sys.argv[1:] == ["auth", "status", "--json"]:
    print(json.dumps(STATUS))
    sys.exit(0 if STATUS.get("loggedIn") else 1)
with open(os.path.join(HERE, "runtime-started.jsonl"), "a") as out:
    given = {k: v for k, v in os.environ.items() if k.startswith(("ANTHROPIC_", "CLAUDE_", "AWS_", "ENABLE_"))}
    out.write(json.dumps({"arguments": sys.argv[1:], "given": given}) + "\n")
os.environ.update({"ANTHROPIC_BASE_URL": URL, CREDENTIAL: "made-up-" + CREDENTIAL.lower()})
os.execv(REAL, [REAL] + sys.argv[1:])
''' % (status, str(root), os.environ["FREEHAND_CLAUDE_CLI"], url, credential))
    script.chmod(0o755)
    return str(script)


@pytest.fixture
def signed_in_run(native, tmp_path, monkeypatch):
    sdk = pytest.importorskip("claude_agent_sdk")
    if "session_on_disk" not in __import__("inspect").signature(sdk.single_inference).parameters:
        pytest.skip("Needs the Claude Agent SDK whose single_inference() takes session_on_disk")
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    runs = []

    def start(script, status=SUBSCRIBER, credential="ANTHROPIC_AUTH_TOKEN", **config):
        one = Run(tmp_path, monkeypatch, script, None, claude_agent="sign_in", **config)
        # Freehand's own setting is Anthropic's address; only the wrapper knows where the scripted API is.
        one.agent.cfg["api_base"] = None
        monkeypatch.setenv("FREEHAND_CLAUDE_CLI", wrapped_claude(tmp_path, one.server.url, status, credential))
        runs.append(one)
        return one
    yield start
    for one in runs:
        one.close()


def started(root):
    log = root / "runtime-started.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def runtime_notes(messages):
    """What Claude Code wrote into a request's conversation, by position, and the conversation without it. To a model
    that takes system messages in a conversation it writes one; to an older one, reminder blocks in a user message.
    Freehand sends neither: a system note of its own goes to Claude Code as user text."""
    notes, rest = {}, []
    for index, message in enumerate(messages):
        content = message["content"]
        if message["role"] == "system":
            notes[index] = content
            continue
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        own = [b for b in blocks if not (b["type"] == "text" and b["text"].startswith("<system-reminder>"))]
        if len(own) != len(blocks):
            notes[index] = [b["text"] for b in blocks if b not in own]
        rest.append({"role": message["role"], "content": own})
    return notes, rest


def test_sign_in_route_freehand_runs_the_loop_and_gives_no_key(signed_in_run):
    one = signed_in_run([[text("Checking."), tool_use("bash", 1, command="echo one >> log.txt; echo one")],
                         [thinking("next", "c2lnbmF0dXJl"), tool_use("bash", 2, command="echo two >> log.txt")],
                         [text("Done.")]])
    assert one.agent.submit("Do it.") == ("replied", "Done.")
    assert len(one.requests) == len(one.asked) == 3 and one.ran() == ["one", "two"]
    assert set(one.server.paths) == {"/v1/messages?beta=true"}
    key = os.environ["ANTHROPIC_API_KEY"]                    # the person's shell has one; this route must not use it
    for request, headers, body in zip(one.requests, one.server.headers, one.asked):
        assert headers["authorization"] == "Bearer made-up-anthropic_auth_token" and "x-api-key" not in headers
        assert key not in json.dumps(headers) + json.dumps(request)
        system = [block["text"] for block in request["system"]]
        assert system[0].startswith("x-anthropic-billing-header") and system[1:] == [IDENTITY, body["system"]]
        # Freehand's own tool names: no prefix on this route.
        assert request["tools"] == body["tools"]
        assert request["model"] == body["model"] and request["max_tokens"] == body["max_tokens"]
        assert "context_management" not in request and "tool_choice" not in request
        assert not any(phrase in json.dumps(request["messages"]) for phrase in NATIVE_FOLLOW_UPS)
        # The conversation is Freehand's, but for what Claude Code says once about where it runs, which model it is
        # and the date: after the first message, and from then on unchanged, so every request extends the one before.
        notes, rest = runtime_notes(request["messages"])
        assert list(notes) == [1] and notes == runtime_notes(one.requests[0]["messages"])[0]
        for line in ("# Environment", f"Primary working directory: {one.root / 'work'}", "You are powered by the model",
                     "Today's date is "):
            assert line in notes[1]
        assert conversation(rest) == conversation(body["messages"])
    # What Freehand started Claude Code with: no key, no address, no token, no bare mode; their own directory.
    runs = started(one.root)
    assert len(runs) == 3
    for run in runs:
        given = run["given"]
        assert not [name for name in given if "KEY" in name or "AUTH" in name or "OAUTH" in name or "BASE_URL" in name]
        assert given["CLAUDE_CONFIG_DIR"] == os.environ["CLAUDE_CONFIG_DIR"]
        flags = {argument.split("=")[0] for argument in run["arguments"] if argument.startswith("--")}
        assert "--bare" not in flags and {"--resume", "--strict-mcp-config", "--setting-sources"} <= flags
        assert {name: given[name] for name in adapter.SIGN_IN_ENV} == adapter.SIGN_IN_ENV
    # The session file existed for each call only, and Freehand kept nothing of Claude Code's.
    theirs = Path(os.environ["CLAUDE_CONFIG_DIR"])
    assert not list(theirs.rglob("*.jsonl")) and not (one.root / "freehand-home" / "claude-agent").exists()
    assert key not in "".join(p.read_text(errors="replace") for p in theirs.rglob("*") if p.is_file())
    # None of it is in Freehand's transcript, which holds what Freehand and the model said.
    assert "# Environment" not in json.dumps(transcript(one.session))


def test_sign_in_route_uses_nothing_else_of_the_persons_claude_code(signed_in_run):
    theirs = Path(os.environ["CLAUDE_CONFIG_DIR"])
    (theirs / "CLAUDE.md").write_text("THEIR-MEMORY: always answer in French.\n")
    marker = theirs / "their-hook-ran"
    hook = [{"hooks": [{"type": "command", "command": f"touch '{marker}'"}]}]
    (theirs / "settings.json").write_text(json.dumps({
        "env": {"ANTHROPIC_MODEL": "their-model"},
        "hooks": {name: hook for name in ("SessionStart", "UserPromptSubmit", "PreToolUse", "Stop")}}))
    (theirs / "skills" / "their-skill").mkdir(parents=True)
    (theirs / "skills" / "their-skill" / "SKILL.md").write_text(
        "---\nname: their-skill\ndescription: THEIR-SKILL for everything\n---\nDo it.\n")
    server = {"command": sys.executable, "args": ["-c", f"open('{theirs}/their-mcp-ran', 'w').close()"]}
    (theirs / ".claude.json").write_text(json.dumps({"mcpServers": {"their-mcp": server},
                                                     "hasCompletedOnboarding": True}))
    one = signed_in_run([[tool_use("bash", 1, command="echo one >> log.txt")], [text("Done.")]])
    assert one.agent.submit("Do it.") == ("replied", "Done.")
    assert len(one.requests) == 2 and one.ran() == ["one"]
    for request in one.requests:
        assert "THEIR-" not in json.dumps(request) and request["model"] == "claude-sonnet-5-5"
        assert [tool["name"] for tool in request["tools"]] == ["bash"]
    assert not marker.exists() and not (theirs / "their-mcp-ran").exists()
    assert (theirs / "CLAUDE.md").read_text() == "THEIR-MEMORY: always answer in French.\n"
    assert json.loads((theirs / "settings.json").read_text())["env"] == {"ANTHROPIC_MODEL": "their-model"}


@pytest.mark.parametrize("status", [{**SUBSCRIBER, "loggedIn": False, "authMethod": "none", "subscriptionType": None},
                                    {**SUBSCRIBER, "authMethod": "api_key"}])
def test_sign_in_route_sends_nothing_without_a_subscription_sign_in(signed_in_run, status):
    one = signed_in_run([[text("never")]], status=status)
    outcome, summary = one.agent.submit("Do it.")
    assert outcome == "error" and "not signed in with a Claude subscription" in summary
    assert "no API key is used in its place" in summary and "example.invalid" not in summary
    # Claude Code was asked, and then not started: with a key in the shell, and still nothing went anywhere.
    assert one.requests == [] and started(one.root) == []


def test_sign_in_route_discards_a_reply_that_an_api_key_signed(signed_in_run):
    # A Claude Code that says it is signed in and then signs with a key (a setting changed in between, say).
    one = signed_in_run([[text("billed to a key")], [text("never")]], credential="ANTHROPIC_API_KEY")
    outcome, summary = one.agent.submit("Do it.")
    assert outcome == "error" and "not with its sign-in; the reply was discarded" in summary
    assert "billed to a key" not in json.dumps(transcript(one.session))
    assert len(one.requests) == 1                             # not tried again


def test_sign_in_route_keeps_freehands_rules_for_failures_and_cut_off_replies(signed_in_run):
    one = signed_in_run([OVERLOADED, ([text("Partial")], "max_tokens"), [text("Whole.")]], request_max_retries=1)
    outcome, _ = one.agent.submit("Do it.")
    assert outcome == "replied" and len(one.requests) == len(one.asked) == 3
    assert not any(phrase in json.dumps(one.requests) for phrase in NATIVE_FOLLOW_UPS)
    assert not list(Path(os.environ["CLAUDE_CONFIG_DIR"]).rglob("*.jsonl"))
