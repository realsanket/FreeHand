"""Claude through the Claude Code runtime, one reply at a time: the `claude-agent` provider (docs/claude-agent.md).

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
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from fake_providers import FakeAnthropic, text, thinking, tool_use
from fakes import make_session, transcript
from test_acp import Peer, updates
from freehand import claude_turn as adapter, session as sessions
from freehand.runtime import claude_turn, compaction, providers
from freehand.runtime.agent import DEFAULT_CONFIG, Agent, Cancelled
from freehand.runtime.claude_turn import Bridge, ClaudeTurn, ClaudeTurnError

OLD_PREFIX = f"mcp__{adapter.SERVER}__"      # what an earlier version put before each tool's name
IDENTITY = "You are a Claude agent, built on Anthropic's Claude Agent SDK."
# What Claude Code itself says to a model after a cut-off reply, a refusal or an overflow. None of it may ever be sent.
NATIVE_FOLLOW_UPS = ("Output token limit hit", "safety classifier", "compaction retry", "Continue from where you left")
OVERLOADED = ("error", 529, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
TOO_LONG = ("error", 400, {"type": "error", "error": {"type": "invalid_request_error",
                                                      "message": "prompt is too long: 250000 tokens > 200000 maximum"}})


def bash(number, command):
    return tool_use("bash", number, command=command)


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


PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"


def new_agent(tmp_path, url="http://127.0.0.1:1", **config):
    h = make_session(tmp_path, url, **{"provider": "claude-agent", "api_key_env": "ANTHROPIC_API_KEY",
                                       "model": "claude-sonnet-5-5", "shell_environment_policy": {"inherit": "core"},
                                       **config})
    agent = Agent(h)
    agent.start()
    agent._sleep = lambda seconds: None
    return agent, h


def via(agent):
    """What the claude-agent provider sends through."""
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

def test_it_is_a_provider_of_its_own(isolated, tmp_path):
    assert set(providers.PROVIDERS) == {"openai-responses", "openai-chat", "anthropic", "copilot", "claude-agent"}
    agent, _ = new_agent(tmp_path)
    assert type(agent.provider) is providers.ClaudeAgent and type(via(agent)) is ClaudeTurn
    assert agent.provider.name == "claude-agent" and agent.cfg["provider"] == "claude-agent"
    # The Anthropic provider's transcript format, prompt, tools, prices and key; only the way to the model differs.
    assert providers.format_of("claude-agent") == "anthropic" == via(agent).name
    assert providers.FORMAT_NAMES["claude-agent"] == providers.FORMAT_NAMES["anthropic"]
    assert agent.provider.image_part == providers.Anthropic.image_part
    assert agent.provider.tools(agent.tools) == providers.Anthropic().tools(agent.tools)
    assert agent.credentials() == (os.environ["ANTHROPIC_API_KEY"], "api_key")
    assert claude_turn.route(agent.cfg) == claude_turn.KEY
    # The direct provider never touches it.
    other, _ = new_agent(tmp_path / "off", provider="anthropic")
    assert type(other.provider) is providers.Anthropic
    other.items.append(other.provider.user([{"type": "input_text", "text": "hi"}]))
    with pytest.raises(Exception) as failure:
        other.provider.send(other, "key", "api_key")
    assert not isinstance(failure.value, ClaudeTurnError) and other.provider._claude_agent is None


@pytest.mark.parametrize("legacy,route,auth", [(True, "api_key", (None, "auto")),
                                               ("sign_in", "sign_in", ("claude_code",))])
def test_the_older_setting_of_the_anthropic_provider_is_read_as_the_provider(isolated, tmp_path, legacy, route, auth):
    assert DEFAULT_CONFIG["claude_agent"] is False and "claude_agent" in sessions.USER_SETTINGS
    agent, h = new_agent(tmp_path, provider="anthropic", claude_agent=legacy)
    assert type(agent.provider) is providers.ClaudeAgent and agent.cfg["provider"] == "claude-agent"
    assert "claude_agent" not in agent.cfg and agent.cfg.get("auth") in auth
    assert claude_turn.route(agent.cfg) == route
    # Read that way, not rewritten: the session's file is as it was written.
    kept = json.loads((h / "config.json").read_text())
    assert kept["provider"] == "anthropic" and kept["claude_agent"] == legacy
    # Settings that reach the provider unread (a test, a tool) take the same route by either name.
    assert claude_turn.route({"provider": "anthropic", "claude_agent": legacy}) == route


@pytest.mark.parametrize("cfg", [
    {"provider": "anthropic"}, {"provider": "anthropic", "claude_agent": False},
    {"provider": "openai-responses", "claude_agent": True},        # the setting was the anthropic provider's alone
    {"provider": "anthropic", "claude_agent": "signin"},           # no route it ever named: the request refuses it
    {"provider": "anthropic", "claude_agent": True, "auth": "google"},
    {"provider": "claude-agent"}, {"provider": "claude-agent", "auth": "claude_code"}])
def test_settings_in_todays_names_or_naming_no_route_are_left_as_they_are(cfg):
    assert providers.migrated(cfg) is cfg


def test_an_object_of_the_direct_provider_never_answers_for_the_claude_agent_provider(isolated, tmp_path, monkeypatch):
    # A session whose settings came to name the provider after its object was made (a setting changed in memory).
    agent, _ = new_agent(tmp_path, provider="anthropic")
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "hi"}]))
    agent.cfg.update(provider="claude-agent", auth="claude_code")
    monkeypatch.setattr(providers, "anthropic_client", lambda *a, **k: pytest.fail("a request of Freehand's own"))
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, os.environ["ANTHROPIC_API_KEY"], "api_key")
    assert failure.value.body == claude_turn.SIGN_IN_OFF


def test_the_persons_setting_reaches_new_sessions(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    settings = tmp_path / "config.json"
    for written, auth in (({"provider": "claude-agent"}, "auto"),
                          ({"provider": "anthropic", "claude_agent": True}, "auto"),
                          ({"provider": "claude-agent", "auth": "claude_code"}, "claude_code"),
                          ({"provider": "anthropic", "claude_agent": "sign_in"}, "claude_code")):
        settings.write_text(json.dumps(written))
        made = sessions.new_config(tmp_path, interactive=True)
        assert (made["provider"], made["auth"], made["api_key_env"]) == ("claude-agent", auth, "ANTHROPIC_API_KEY")
        assert "claude_agent" not in made and made["model"] == sessions.DEFAULT_MODELS["anthropic"]
        assert json.loads(settings.read_text()) == written          # the person's file is read, never rewritten
    settings.write_text(json.dumps({"provider": "anthropic"}))
    made = sessions.new_config(tmp_path, interactive=True)
    assert made["provider"] == "anthropic" and "claude_agent" not in made      # the default, off, applies
    # One provider named for one session beside settings that name the other: the route is the named provider's.
    settings.write_text(json.dumps({"provider": "anthropic", "claude_agent": True}))
    assert sessions.new_config(tmp_path, interactive=True, overrides={"provider": "anthropic"})["provider"] == (
        "claude-agent")                                             # the setting is theirs for every anthropic session
    settings.write_text(json.dumps({"provider": "claude-agent", "auth": "claude_code"}))
    direct = sessions.new_config(tmp_path, interactive=True, overrides={"provider": "anthropic"})
    assert direct["provider"] == "anthropic" and direct["auth"] == "auto"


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
    process = subprocess.Popen([sys.executable, "-m", "freehand.claude_turn"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True)

    def ask(line):
        process.stdin.write(line + "\n")
        process.stdin.flush()
        return json.loads(process.stdout.readline())

    answer = ask('{"operation": "nothing", "id": 7}')
    assert answer["error"] in (claude_turn.INSTALL, "Unknown Claude Code adapter operation.")
    assert answer["id"] == 7 and "result" not in answer
    assert ask('{"operation": "stop", "id": 8}') == {"id": 8, "stopped": True}    # nothing of it runs: said at once
    assert "invalid request" in ask("not json")["error"] and "invalid request" in ask('["a", "list"]')["error"]
    process.stdin.close()                                        # its input ends, and it leaves
    assert process.wait(timeout=30) == 0
    # Asked to remove what a killed adapter left: nothing is there, and it says so and leaves.
    swept = subprocess.run([sys.executable, "-m", "freehand.claude_turn", "sweep"], capture_output=True, text=True,
                           timeout=60, stdin=subprocess.DEVNULL)
    assert json.loads(swept.stdout) == {"swept": []} and swept.returncode == 0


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
    beside = ("key", "api_base", "config_dir", "approved_version")
    assert [{name: body.pop(name) for name in beside} for body in stub.bodies] == [
        {"key": key, "api_base": "http://127.0.0.1:1", "config_dir": str(tmp_path / "freehand-home" / "claude-agent"),
         "approved_version": None}] * 2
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


def picture(name):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": name}}


def shown(name):
    return {"role": "user", "content": [{"type": "text", "text": f"The picture {name}."}, picture(name)]}


def result(n, output="out", **more):
    return {"type": "tool_result", "tool_use_id": f"t{n}", "content": output, **more}


def edited(before, after):
    return {"role": "user", "content": f"[harness] loaded your edited transcript.json ({before} -> {after} items).\n"
                                       "[harness] turn 2"}


def test_pictures_the_model_views_go_inside_the_tool_result():
    asked = {"role": "assistant", "content": [tool_use("bash", 1, command="see")]}
    results = {"role": "user", "content": [result(1), result(2)]}
    sent = [asked, results, shown("a"), shown("b"), edited(4, 6)]
    kept = copy.deepcopy(sent)
    inside = [{"type": "text", "text": "out"}, *shown("a")["content"], *shown("b")["content"]]
    expected = [asked, {"role": "user", "content": [result(1), result(2, inside)]}, edited(4, 6)]
    assert claude_turn.viewed_in_results(sent) == expected and sent == kept       # the transcript is not changed
    # The person's picture comes after the note, or before one that counts fewer messages: it stays theirs.
    assert claude_turn.viewed_in_results([*sent, shown("mine")]) == [*expected, shown("mine")]
    assert claude_turn.viewed_in_results([asked, results, shown("mine"), shown("a"), edited(4, 5)]) == [
        asked, {"role": "user", "content": [result(1), result(2, inside[:3])]}, shown("mine"), edited(4, 5)]
    for untouched in ([asked, results, shown("mine")], [shown("mine"), edited(4, 5)],
                      [asked, results, shown("a"), edited(6, 4)]):
        assert claude_turn.viewed_in_results(untouched) == untouched
    # An error result holds text only, and an empty output leaves no empty text block, which the API refuses.
    failed = {"role": "user", "content": [result(1, ""), result(2, is_error=True)]}
    assert claude_turn.viewed_in_results([asked, failed, shown("a"), edited(4, 5)])[1]["content"] == [
        result(1, shown("a")["content"]), result(2, is_error=True)]
    only = [asked, {"role": "user", "content": [result(1, is_error=True)]}, shown("a"), edited(4, 5)]
    assert claude_turn.viewed_in_results(only) == only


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
import json, signal, subprocess, sys
def say(message):
    print(json.dumps(message), flush=True)
child, mode = None, None
for line in sys.stdin:
    request = json.loads(line)
    number = request["id"]
    if request["operation"] == "stop":
        if mode in ("deaf", "stubborn"):
            continue                                    # an adapter that does not answer
        if mode == "hang" and child is not None:
            child.terminate()
            child.wait()
        say({"id": number, "stopped": True})            # "liar" says so with its child still there
        continue
    mode = request["mode"]
    if mode in ("hang", "deaf", "liar", "stubborn"):
        hard = mode == "stubborn"
        if hard:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # As Claude Code is the adapter's child.
        child = subprocess.Popen(["sh", "-c", "trap '' TERM; sleep 600 & wait"] if hard else ["sleep", "600"])
        open(request["pids"], "w").write(str(child.pid))
        say({"id": number, "runtime": child.pid})
        say({"id": number, "event": "response.output_text.delta", "data": {"delta": "par"}})
    elif mode == "die":
        sys.exit(3)
    elif mode == "refuse":
        say({"id": number, "error": "Overloaded", "status": 529})
    else:
        say({"id": number - 1, "result": {"echo": "of an earlier call"}})
        say({"id": number, "event": "response.output_text.delta", "data": {"delta": "hi"}})
        say({"id": number, "result": {"echo": mode}})
'''


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def gone(pid, within=5.0):
    deadline = time.monotonic() + within
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    return not alive(pid)


@pytest.fixture
def fake_adapter(isolated, tmp_path, monkeypatch):
    script = tmp_path / "fake_adapter.py"
    script.write_text(FAKE_ADAPTER)
    monkeypatch.setattr(claude_turn.pylaunch, "module_command",
                        lambda module, *args, python=None: [python, str(script), *args])
    bridge = Bridge()
    yield bridge
    bridge.close()


def stopped_once_started(bridge, **request):
    started = []

    def check():
        if started:
            raise Cancelled()

    with pytest.raises(Cancelled):
        bridge.request("call", request, notify=started.append, check=check)
    return started


def test_bridge_keeps_a_healthy_adapter_and_replaces_a_lost_one(fake_adapter):
    events = []
    # A reply that carries another call's number is never taken for this call's.
    assert fake_adapter.request("call", {"mode": "one"}, notify=events.append) == {"echo": "one"}
    assert events == [{"id": 1, "event": "response.output_text.delta", "data": {"delta": "hi"}}]
    first = fake_adapter.process.pid
    with pytest.raises(ClaudeTurnError, match="Overloaded") as failure:
        fake_adapter.request("call", {"mode": "refuse"})
    assert failure.value.status == 529 and fake_adapter.process.pid == first     # an orderly error: still usable
    with pytest.raises(ClaudeTurnError, match="adapter stopped") as failure:
        fake_adapter.request("call", {"mode": "die"})
    assert failure.value.status == 0 and fake_adapter.process is None
    assert fake_adapter.request("call", {"mode": "two"}) == {"echo": "two"}
    assert fake_adapter.process.pid != first


def test_a_stopped_call_is_ended_by_asking_and_the_adapter_stays(fake_adapter, tmp_path):
    pids = tmp_path / "child.pid"
    stopped_once_started(fake_adapter, mode="hang", pids=str(pids))
    child, adapter_pid = int(pids.read_text()), fake_adapter.process.pid
    # The adapter said it stopped, and Freehand looked for itself: the process it had named is gone.
    assert fake_adapter.last_stop == "asked" and fake_adapter.last_runtime == child and not alive(child)
    assert fake_adapter.process.poll() is None
    assert fake_adapter.request("call", {"mode": "after"}) == {"echo": "after"}
    # A call that runs out of time ends the same way.
    with pytest.raises(ClaudeTurnError, match="timed out"):
        fake_adapter.request("call", {"mode": "hang", "pids": str(pids)}, timeout=0.3,
                             notify=lambda message: time.sleep(0.4))
    assert fake_adapter.last_stop == "asked" and not alive(int(pids.read_text()))
    assert fake_adapter.process.pid == adapter_pid
    assert fake_adapter.request("call", {"mode": "again"}) == {"echo": "again"}


@pytest.mark.parametrize("mode", ["deaf", "liar", "stubborn"])
def test_an_adapter_that_does_not_stop_is_killed_with_what_it_started(fake_adapter, tmp_path, monkeypatch, mode):
    # One that does not answer, one that says it stopped while Claude Code is still there, and one that also ignores
    # being told to terminate: each is ended for certain, with everything it started, within a bound.
    monkeypatch.setattr(claude_turn, "STOP_WAIT", 0.6)
    monkeypatch.setattr(claude_turn, "LEAVE_WAIT", 0.6)
    pids = tmp_path / "child.pid"
    began = time.monotonic()
    stopped_once_started(fake_adapter, mode=mode, pids=str(pids))
    assert time.monotonic() - began < 8
    assert fake_adapter.last_stop == "killed" and fake_adapter.process is None and fake_adapter.gone is True
    assert gone(int(pids.read_text()))
    assert fake_adapter.request("call", {"mode": "after"}) == {"echo": "after"}      # a fresh adapter


def test_closing_ends_an_idle_adapter_and_only_signals_a_busy_one(fake_adapter, tmp_path):
    assert fake_adapter.request("call", {"mode": "one"}) == {"echo": "one"}
    idle = fake_adapter.process
    fake_adapter.close()                         # its input ends, and it leaves by itself
    assert fake_adapter.process is None and idle.poll() == 0
    # During a call, close() comes from another thread (the person's stop): the call ends itself, by asking.
    pids = tmp_path / "child.pid"
    failure = []

    def call():
        try:
            fake_adapter.request("call", {"mode": "hang", "pids": str(pids)})
        except ClaudeTurnError as exc:
            failure.append(exc)

    worker = threading.Thread(target=call)
    worker.start()
    deadline = time.monotonic() + 10
    while not pids.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.2)
    fake_adapter.close()
    worker.join(15)
    assert [str(exc) for exc in failure] == ["The call to Claude Code was stopped."] and failure[0].status == 0
    assert fake_adapter.last_stop == "asked" and fake_adapter.process.poll() is None
    assert not alive(int(pids.read_text()))


def test_a_killed_adapters_session_files_are_swept_by_a_fresh_one(fake_adapter, tmp_path, monkeypatch):
    # Nothing is run when no record is there; with one, a one-shot adapter is asked and what it removed is returned.
    asked = []
    real = subprocess.run
    monkeypatch.setattr(claude_turn.subprocess, "run", lambda command, **how: (asked.append(command),
                                                                              real(command, **how))[1])
    assert fake_adapter.sweep() == [] and asked == []
    records = Path(claude_turn.records_dir())
    records.mkdir(parents=True)
    (records / "0b0b0b0b-0000-4000-8000-000000000000.json").write_text("{}")
    sweeper = tmp_path / "sweeper.py"
    sweeper.write_text("import json, sys\nassert sys.argv[1:] == ['sweep']\n"
                       "print(json.dumps({'swept': [{'session': 'one', 'removed': True, 'why': 'test'}]}))\n")
    monkeypatch.setattr(claude_turn.pylaunch, "module_command",
                        lambda module, *args, python=None: [python, str(sweeper), *args])
    assert fake_adapter.sweep() == [{"session": "one", "removed": True, "why": "test"}] and len(asked) == 1
    sweeper.write_text("raise SystemExit(3)\n")              # a sweep that fails is no reason to fail the call
    assert fake_adapter.sweep() == []


def test_what_a_sweep_did_is_said_for_the_person_to_read():
    swept = [{"session": "a", "removed": True, "why": "its call ended without removing it", "stopped": 4141},
             {"session": "b", "removed": True, "why": "its call ended while writing it"},
             {"session": "c", "removed": False, "why": claude_turn.RUNNING},
             {"session": "d", "removed": False, "why": "it no longer begins with what was written"},
             {"session": "e", "removed": False, "why": claude_turn.ALREADY_GONE}, "not an entry"]
    assert claude_turn.swept_notes(swept) == [
        claude_turn.STOPPED.format(count=1), claude_turn.SWEPT.format(count=2),
        claude_turn.STILL_RUNNING.format(count=1), claude_turn.KEPT.format(count=1)]
    # A record whose file was gone already is nothing to tell anyone about.
    assert claude_turn.swept_notes([swept[4]]) == claude_turn.swept_notes(None) == claude_turn.swept_notes([]) == []


def tidying():
    return [thread for thread in threading.enumerate() if thread.name == "freehand-claude-tidy"]


def test_what_an_earlier_freehand_left_is_looked_for_once_whichever_provider_is_used(isolated, tmp_path, monkeypatch):
    swept = []
    monkeypatch.setattr(Bridge, "sweep", lambda self: (swept.append(1), [
        {"session": "one", "removed": True, "why": "its call ended without removing it", "stopped": 4141}])[1])
    monkeypatch.setattr(claude_turn, "TIDIED", False)
    home = Path(os.environ["FREEHAND_HOME"])
    # No record: nothing is started, and not even Freehand's folder is made to look into.
    assert claude_turn.tidy() is None and swept == [] and not home.exists()
    records = Path(claude_turn.records_dir())
    records.mkdir(parents=True)
    (records / "0b0b0b0b-0000-4000-8000-000000000000.json").write_text("{}")
    assert claude_turn.tidy() is None and swept == []         # once in a process, and that was it
    monkeypatch.setattr(claude_turn, "TIDIED", False)
    agent = Agent(make_session(tmp_path, "http://127.0.0.1:1"))   # the default provider: not this one at all
    agent.log_to_stderr = False
    agent.start()
    assert agent.provider.name != providers.CLAUDE_AGENT
    for thread in tidying():
        thread.join(30)
    assert swept == [1]
    log = (agent.log_dir / "harness.log").read_text()
    assert claude_turn.STOPPED.format(count=1) in log and claude_turn.SWEPT.format(count=1) in log
    agent.start()
    assert swept == [1] and tidying() == []


@pytest.mark.parametrize("fails", ["the look", "the sweep"])
def test_tidying_up_never_stops_a_session_from_starting(isolated, tmp_path, monkeypatch, fails):
    def broken(*args, **kwargs):
        raise RuntimeError("no")
    monkeypatch.setattr(claude_turn, "TIDIED", False)
    records = Path(claude_turn.records_dir())
    records.mkdir(parents=True)
    (records / "0b0b0b0b-0000-4000-8000-000000000000.json").write_text("{}")
    monkeypatch.setattr(*((claude_turn, "tidy") if fails == "the look" else (Bridge, "sweep")), broken)
    agent = Agent(make_session(tmp_path, "http://127.0.0.1:1"))
    agent.start()
    for thread in tidying():
        thread.join(30)
    assert agent.state_loaded and not (agent.log_dir / "harness.log").exists()


def slow_claude(tmp_path):
    """An executable that says it was started and then never answers."""
    script, said = tmp_path / "slow-claude", tmp_path / "asked.pid"
    script.write_text(f"#!{sys.executable}\nimport os, time\nwith open({str(said)!r}, 'w') as out:\n"
                      "    out.write(str(os.getpid()))\ntime.sleep(120)\n")
    script.chmod(0o755)
    return str(script), said


def test_a_call_stopped_while_claude_code_is_asked_for_its_sign_in_leaves_no_process(isolated, tmp_path):
    cli, said = slow_claude(tmp_path)

    async def stopped() -> int:
        asking = asyncio.ensure_future(adapter.signed_in(cli, {}))
        while not (said.exists() and said.read_text()):
            await asyncio.sleep(0.02)
        asking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asking
        return int(said.read_text())
    # Gone when the call has ended, not up to half a minute later.
    assert not alive(asyncio.run(stopped()))


def test_a_claude_code_that_never_says_how_it_is_signed_in_is_ended_and_nothing_is_sent(isolated, tmp_path,
                                                                                         monkeypatch):
    cli, said = slow_claude(tmp_path)
    monkeypatch.setattr(adapter, "STATUS_TIMEOUT", 1.0)
    with pytest.raises(ClaudeTurnError) as failure:
        asyncio.run(adapter.signed_in(cli, {}))
    assert str(failure.value) == adapter.NO_STATUS and not alive(int(said.read_text()))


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


class Options(dict):
    """The SDK's options as the fake keeps them: compared as what was set, read as the SDK's are."""
    __getattr__ = dict.__getitem__


def fake_sdk(outcome):
    class SingleInferenceError(Exception):
        def __init__(self, message, status=None):
            super().__init__(message)
            self.status = status

    class InferenceBoundaryError(SingleInferenceError):
        pass

    class ClaudeCodeVersionError(SingleInferenceError):
        def __init__(self, message, version=None, started=False):
            super().__init__(message)
            self.version, self.started = version, started

    calls = []
    errors = SimpleNamespace(SingleInferenceError=SingleInferenceError, InferenceBoundaryError=InferenceBoundaryError,
                             ClaudeCodeVersionError=ClaudeCodeVersionError)

    async def single_inference(messages, *, session_records=None, accepted_versions=None, **kwargs):
        calls.append((messages, {**kwargs, "session_records": session_records}))
        sdk.accepted.append(accepted_versions)
        result = outcome(errors)
        if isinstance(result, Exception):
            raise result
        return result

    async def claude_code_version(cli_path=None, env=None):
        sdk.asked.append((cli_path, env))
        return sdk.installed

    sdk = SimpleNamespace(**vars(errors), HostTool=lambda name, description, schema: (name, description, schema),
                          calls=calls, ClaudeAgentOptions=lambda **options: Options(options),
                          single_inference=single_inference, TESTED_CLAUDE_CODE_VERSIONS=(RUNTIME,),
                          claude_code_version=claude_code_version, installed=RUNTIME, asked=[], accepted=[])
    return sdk


RUNTIME = "2.1.353"            # a Claude Code version the fake SDK calls tested
REQUEST = {"model": "claude-opus-5-5", "system": "SYSTEM", "messages": [{"role": "user", "content": "hi"}],
           "tools": [{"name": "bash", "description": "Run it.", "input_schema": {"type": "object"}}],
           "max_tokens": 4096, "thinking": {"type": "adaptive"}, "effort": "xhigh", "workdir": None,
           "key": "sk-ant-test-key", "api_base": None, "config_dir": "/freehand-home/claude-agent"}


def test_adapter_options_carry_freehands_settings(isolated, monkeypatch):
    reply = SimpleNamespace(content=[{"type": "text", "text": "ok"}], stop_reason="end_turn", model="m",
                            usage={"input_tokens": 1}, result_subtype="error_max_budget_usd", appended_text=None,
                            claude_code_version="2.1.400")
    sdk = fake_sdk(lambda errors: reply)
    said = []
    assert asyncio.run(adapter.call(sdk, REQUEST, said.append)) == {
        "content": reply.content, "stop_reason": "end_turn", "usage": reply.usage, "model": "m",
        "ended": "error_max_budget_usd", "runtime_version": "2.1.400", "runtime_tested": False}
    (messages, sent), = sdk.calls
    assert messages == REQUEST["messages"] and sent["server_name"] == adapter.SERVER
    assert sent["tools"] == [("bash", "Run it.", {"type": "object"})]
    # The conversation is a session file in Freehand's own Claude Code directory for the length of the call, with a
    # record of it in Freehand's folder; the tools keep Freehand's names; a stop is bounded.
    assert (sent["session_on_disk"], sent["prefix_tool_names"]) == (True, False)
    assert sent["session_records"] == claude_turn.records_dir() and sent["stop_timeout"] == adapter.STOP_TIMEOUT
    assert "announcements" not in sent                       # the key route has none: bare mode says nothing
    sent["on_process"](4242)
    assert said == [{"runtime": 4242}]
    sent["on_account"]({"apiKeySource": "ANTHROPIC_API_KEY", "tokenSource": "none", "apiProvider": "firstParty"})
    # No start of Claude Code may replace the executable in the background: the version asked for is the one used.
    env = {"ANTHROPIC_API_KEY": "sk-ant-test-key", "CLAUDE_CONFIG_DIR": "/freehand-home/claude-agent",
           "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1",
           "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"}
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


# ---- auth "claude_code": Claude Code's own sign-in, off unless the person turns it on --------------------------- #

def signing_in(tmp_path, monkeypatch, switch="1", **config):
    """A session set to Claude Code's own sign-in, at Anthropic's own address, with or without the person's switch."""
    if switch is not None:
        monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, switch)
    agent, _ = new_agent(tmp_path, **{"auth": "claude_code", **config})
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
    # Not looked for at all: with this route Freehand reads no key, from the shell or from what it saved.
    assert agent.credentials() == (None, "claude_code")


@pytest.mark.parametrize("cfg", [{"provider": "claude-agent", "auth": "claude_code"},
                                 {"provider": "anthropic", "claude_agent": "sign_in"}])
def test_freehands_own_check_before_a_session_follows_the_route(isolated, monkeypatch, cfg):
    # Off: said before anything starts, with a key in the shell or without.
    assert sessions.credentials_problem(cfg) == claude_turn.SIGN_IN_OFF
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert sessions.credentials_problem(cfg) == claude_turn.SIGN_IN_OFF
    # On: no key is asked for, since none is used. Claude Code is asked about its sign-in before each request.
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    assert sessions.credentials_problem(cfg) is None
    # The key route and the direct provider still need their key.
    for needs_key in ({"provider": "claude-agent"}, {"provider": "claude-agent", "auth": "api_key"},
                      {"provider": "anthropic", "claude_agent": True}, {"provider": "anthropic"}):
        assert "No Anthropic API key" in sessions.credentials_problem(needs_key)
    # Settings that name no route, or two, are said to be wrong before a session starts.
    assert "is neither" in sessions.credentials_problem({"provider": "claude-agent", "auth": "subscription"})
    assert "is neither" in sessions.credentials_problem({"provider": "anthropic", "claude_agent": "signin"})
    assert "two different credentials" in sessions.credentials_problem(
        {"provider": "claude-agent", "auth": "claude_code", "claude_agent": True})


@pytest.mark.parametrize("settings", [
    *[{"provider": "anthropic", "claude_agent": value}
      for value in ("signin", "sign-in", "subscription", "oauth", 1, "true", ["sign_in"])],
    *[{"auth": value} for value in ("sign_in", "claude", "claude-code", "subscription", "oauth", "chatgpt", "none",
                                    "google", 1, True, ["claude_code"])],
    {"auth": "claude_code", "claude_agent": True}, {"auth": "api_key", "claude_agent": "sign_in"},
    {"claude_agent": "sign_in"}, {"auth": "claude_code", "claude_agent": "subscription"}])
def test_a_setting_that_names_no_route_sends_nothing(isolated, tmp_path, monkeypatch, settings):
    # A misspelt route, or two that disagree, must not quietly become the API key route: that is a different bill.
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    agent, _ = new_agent(tmp_path, **settings)
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "hi"}]))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, os.environ["ANTHROPIC_API_KEY"], "api_key")
    assert failure.value.status == 400 and "nothing was sent" in failure.value.body.replace(
        "they cannot be used", "nothing was sent")
    assert via(agent).bridge is None


def test_the_sign_in_route_gives_claude_code_no_key_and_no_address(isolated, tmp_path, monkeypatch):
    agent = signing_in(tmp_path, monkeypatch)
    stub = via(agent).bridge = StubBridge([text("ok")], [text("ok")])
    key = os.environ["ANTHROPIC_API_KEY"]
    for token, kind in ((key, "api_key"), (None, "none")):          # Freehand found a key, or found none
        agent.provider.send(agent, token, kind)
    for sent in stub.bodies:
        connection = {name: sent[name] for name in sent if name not in via(agent).body(agent)}
        assert connection == {"sign_in": True, "claude_config_dir": os.environ["CLAUDE_CONFIG_DIR"],
                              "approved_version": None}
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
    stub = via(agent).bridge = PlanBridge(plan, [text("ok")], [text("more")], [text("more")])
    logged = []
    monkeypatch.setattr(agent, "log", logged.append)
    assert agent.provider.send(agent, None, "none")["output"] == [text("ok")]
    assert (claude_turn.EXTRA_USAGE in logged) is said and via(agent).plan == (plan or {})
    if not said:
        assert agent.provider.send(agent, None, "none")["output"] == [text("more")]
        return
    # And nothing follows it unasked: the next request is refused before anything starts, and is not tried again.
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, None, "none")
    assert failure.value.status == 400 and failure.value.body == claude_turn.EXTRA_USAGE_STOP.format(kind="")
    assert "/usage-credits" in failure.value.body and len(stub.bodies) == 1
    status, summary = agent.run_turn(interactive=True)
    assert status == "error" and "extra usage" in summary and len(stub.bodies) == 1
    # The person's own word lets it go on, at that price.
    monkeypatch.setenv(claude_turn.EXTRA_USAGE_SWITCH, "1")
    assert agent.provider.send(agent, None, "none")["output"] == [text("more")]


def test_the_stop_after_extra_usage_ends_when_the_plan_window_does(isolated, tmp_path, monkeypatch):
    agent = signing_in(tmp_path, monkeypatch)
    ends = time.time() + 3600
    billed = {"status": "allowed", "rateLimitType": "five_hour", "isUsingOverage": True, "resetsAt": ends}
    stub = via(agent).bridge = PlanBridge(billed, [text("ok")], [text("after the reset")])
    agent.provider.send(agent, None, "none")
    with pytest.raises(providers.HTTPStatusError):
        agent.provider.send(agent, None, "none")
    monkeypatch.setattr(claude_turn.time, "time", lambda: ends + 1)
    stub.plan = {"status": "allowed", "rateLimitType": "five_hour", "isUsingOverage": False}
    assert agent.provider.send(agent, None, "none")["output"] == [text("after the reset")]
    assert via(agent).extra_usage is False


@pytest.mark.parametrize("plan,kind", [
    ({"status": "rejected", "rateLimitType": "five_hour", "resetsAt": 1798761600}, "the five-hour window"),
    ({"status": "rejected", "rateLimitType": "seven_day_opus", "resetsAt": 1798761600}, "the weekly limit for Opus"),
    ({"status": "rejected", "rateLimitType": "overage", "overageDisabledReason": "org_level_disabled"}, "extra usage"),
    # A name Freehand has no words for is said as Claude Code gave it, and nothing is made of it.
    ({"status": "rejected", "rateLimitType": "seven_day_overage_included"}, "(seven_day_overage_included)"),
    # The stream named no limit; its usage report shows which one that counts this model is used up.
    ({"status": "rejected", "models": [{"name": "Sonnet", "used": 100}]}, "(the limit for Sonnet)"),
    ({"status": "rejected", "models": [{"name": "Fable", "used": 100}]}, None),
    ({"status": "rejected"}, None)])
def test_a_plan_limit_is_said_once_and_not_tried_again(isolated, tmp_path, monkeypatch, plan, kind):
    agent = signing_in(tmp_path, monkeypatch, request_max_retries=3)
    refused = ClaudeTurnError("You have hit your limit.", 429)
    refused.plan = plan
    stub = via(agent).bridge = StubBridge(refused, [text("never")])
    status, summary = agent.run_turn(interactive=True)
    # Said as what it is, once: the same request would meet the same refusal.
    assert status == "error" and len(stub.bodies) == 1 and "HTTP 400" in summary
    assert "The Claude plan's limit is reached" in summary and "use an API key in its place" in summary
    assert (kind in summary) if kind else "(" not in summary.split("reached")[1].split(".")[0]
    if plan.get("resetsAt"):
        assert time.strftime("resets at %H:%M on %Y-%m-%d", time.localtime(plan["resetsAt"])) in summary
    # With a key there is no plan: the service's own status and words reach Freehand's own rules unchanged.
    other, _ = new_agent(tmp_path / "key", request_max_retries=1)
    other.items.append(other.provider.user([{"type": "input_text", "text": "hi"}]))
    via(other).bridge = StubBridge(refused, [text("never")])
    status, summary = other.run_turn(interactive=True)
    assert status == "error" and "(HTTP 429): You have hit your limit." in summary and "Claude plan" not in summary


def test_an_approved_untested_claude_code_version_is_said_once(isolated, tmp_path, monkeypatch):
    class Versioned(StubBridge):
        def request(self, operation, data, **how):
            return {**super().request(operation, data, **how), **self.versions.pop(0)}

    monkeypatch.setenv(claude_turn.UNTESTED_SWITCH, "2.9.0")
    agent, _ = new_agent(tmp_path)
    agent.items.append(agent.provider.user([{"type": "input_text", "text": "hi"}]))
    stub = via(agent).bridge = Versioned(*[[text("ok")]] * 3)
    stub.versions = [{"runtime_version": RUNTIME, "runtime_tested": True},
                     {"runtime_version": "2.9.0", "runtime_tested": False},
                     {"runtime_version": "2.9.0", "runtime_tested": False}]
    logged = []
    monkeypatch.setattr(agent, "log", logged.append)
    for _ in range(3):
        assert agent.provider.send(agent, "key", "api_key")["output"] == [text("ok")]
    # The adapter is told which version the person approved, with every call, and what answered is said once.
    assert [body["approved_version"] for body in stub.bodies] == ["2.9.0"] * 3
    assert logged == [claude_turn.UNTESTED.format(version="2.9.0")] and "on your approval" in logged[0]


@pytest.mark.parametrize("value", ["1", "yes", "true", "any", "*", "latest", "2", "2.", ".1", "2.1.x || 3", " 2.1.353",
                                   "2.1.353 ", "v2.1.353", ">=2.1.353", "2.1.353,2.1.360"])
def test_an_approval_that_names_no_exact_version_is_refused_and_nothing_is_sent(isolated, tmp_path, monkeypatch,
                                                                              value):
    monkeypatch.setenv(claude_turn.UNTESTED_SWITCH, value)
    said_ = claude_turn.BAD_APPROVAL.format(value=value)
    for agent in (new_agent(tmp_path / "key", request_max_retries=3)[0],
                  signing_in(tmp_path / "sign-in", monkeypatch, request_max_retries=3)):
        if not agent.items:
            agent.items.append(agent.provider.user([{"type": "input_text", "text": "hi"}]))
        stub = via(agent).bridge = StubBridge([text("never")])
        status, summary = agent.run_turn(interactive=True)
        assert status == "error" and said_ in summary and stub.bodies == []
    with pytest.raises(ClaudeTurnError) as failure:
        claude_turn.models({"provider": "claude-agent", "auth": "claude_code", "workdir": str(tmp_path)})
    assert str(failure.value) == said_


@pytest.mark.parametrize("value,approved", [(None, None), ("", None), ("2.1.360", "2.1.360"), ("3.0", "3.0"),
                                            ("2.2.0-beta.1", "2.2.0-beta.1"), ("10.20.30+build.5", "10.20.30+build.5")])
def test_an_approval_names_one_exact_version(monkeypatch, value, approved):
    if value is None:
        monkeypatch.delenv(claude_turn.UNTESTED_SWITCH, raising=False)
    else:
        monkeypatch.setenv(claude_turn.UNTESTED_SWITCH, value)
    assert claude_turn.approved_version() == approved


def reply_of(version=RUNTIME):
    return SimpleNamespace(content=[{"type": "text", "text": "ok"}], stop_reason="end_turn", model="m",
                           usage={"input_tokens": 1}, result_subtype="success", appended_text=None,
                           claude_code_version=version)


@pytest.mark.parametrize("installed,approved,sent", [
    (RUNTIME, None, True),                   # a version the checks were run against
    ("2.1.360", None, False),                # another one, which nobody approved
    ("2.1.360", "2.1.360", True),            # another one, approved by its number
    ("2.1.361", "2.1.360", False),           # the approval was for the version before this one
    ("2.1.360", "2.1", False),               # and for an exact version, not for every one that begins like it
    (None, "2.1.360", False),                # an executable that does not say which it is cannot be approved
    (None, None, False),
])
def test_adapter_starts_only_a_tested_or_approved_claude_code(isolated, monkeypatch, installed, approved, sent):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", "/somewhere/claude")
    sdk = fake_sdk(lambda errors: reply_of(installed))
    sdk.installed = installed
    request = {**REQUEST, "approved_version": approved}
    if sent:
        out = asyncio.run(adapter.call(sdk, request, lambda message: None))
        assert (out["runtime_version"], out["runtime_tested"]) == (installed, installed == RUNTIME)
        # The SDK holds Claude Code to the same versions when it starts: the executable may have been replaced.
        assert sdk.accepted == [(RUNTIME, approved) if approved else (RUNTIME,)] and len(sdk.calls) == 1
    else:
        with pytest.raises(ClaudeTurnError) as failure:
            asyncio.run(adapter.call(sdk, request, lambda message: None))
        said_ = str(failure.value)
        assert failure.value.status == 400 and sdk.calls == [] and "nothing was sent" in said_ and RUNTIME in said_
        if installed:
            # What to set, word for word, for this version and no other.
            assert f"Claude Code {installed} is not a version" in said_
            assert f"{claude_turn.UNTESTED_SWITCH}={installed}:" in said_
        else:
            assert "did not say which version it is" in said_ and claude_turn.UNTESTED_SWITCH not in said_
    # Asked of the executable the call would start, in the call's own environment.
    (cli, env), = sdk.asked
    assert cli == "/somewhere/claude" and env["ANTHROPIC_API_KEY"] == REQUEST["key"]


def test_adapter_asks_for_the_version_before_it_asks_for_the_sign_in(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    for operation in (lambda sdk: adapter.call(sdk, SIGNING_IN, lambda message: None),
                      lambda sdk: adapter.models(sdk, {"sign_in": True, "workdir": None})):
        sdk = sign_in_sdk(said())
        sdk.installed = "2.1.360"
        with pytest.raises(ClaudeTurnError, match="2.1.360 is not a version"):
            asyncio.run(operation(sdk))
        # Not even `claude auth status` was run: an untested Claude Code is not started for anything.
        assert sdk.calls == [] and not (tmp_path / "status-environment.json").exists()


def test_a_claude_code_that_names_another_version_as_it_starts_is_not_used(isolated, monkeypatch):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", "/somewhere/claude")
    sdk = fake_sdk(lambda errors: errors.ClaudeCodeVersionError("no", version="2.1.360", started=True))
    with pytest.raises(ClaudeTurnError) as failure:
        asyncio.run(adapter.call(sdk, REQUEST, lambda message: None))
    assert str(failure.value) == adapter.OTHER_VERSION.format(version="2.1.360", tested=RUNTIME)
    assert failure.value.status == 400 and "no reply of it is used" in str(failure.value)
    # Found by the SDK before it started anything (the executable changed between the two looks): the same refusal.
    sdk = fake_sdk(lambda errors: errors.ClaudeCodeVersionError("no", version="2.1.361"))
    with pytest.raises(ClaudeTurnError, match="2.1.361 is not a version"):
        asyncio.run(adapter.call(sdk, REQUEST, lambda message: None))


def test_an_sdk_that_cannot_hold_claude_code_to_a_version_is_not_used(isolated, monkeypatch):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", "/somewhere/claude")
    older = fake_sdk(lambda errors: reply_of())
    calls = older.calls

    async def single_inference(messages, *, session_records=None, **kwargs):
        calls.append(messages)
    older.single_inference = single_inference
    with pytest.raises(ClaudeTurnError) as failure:
        asyncio.run(adapter.call(older, REQUEST, lambda message: None))
    assert str(failure.value) == adapter.OLD_SDK and calls == []


ACCOUNT = {"apiProvider": "firstParty", "subscriptionType": "Claude Max", "email": "person@example.invalid",
           "organization": "Their Organization"}             # what a signed-in Claude Code says as it starts


@pytest.mark.parametrize("account,refused", [
    (ACCOUNT, None), ({**ACCOUNT, "apiKeySource": "none", "tokenSource": "none"}, None),
    ({**ACCOUNT, "apiKeySource": "ANTHROPIC_API_KEY"}, "ANTHROPIC_API_KEY"),
    ({**ACCOUNT, "apiKeySource": "apiKeyHelper"}, "apiKeyHelper"),
    ({**ACCOUNT, "tokenSource": "ANTHROPIC_AUTH_TOKEN"}, "ANTHROPIC_AUTH_TOKEN"),
    ({**ACCOUNT, "tokenSource": "CLAUDE_CODE_OAUTH_TOKEN"}, "CLAUDE_CODE_OAUTH_TOKEN"),
    ({**ACCOUNT, "subscriptionType": None}, "no subscription sign-in"),
    ({**ACCOUNT, "apiProvider": "bedrock"}, "no subscription sign-in"),
    ({"apiKeySource": "ANTHROPIC_API_KEY", "tokenSource": "none", "apiProvider": "firstParty"}, "ANTHROPIC_API_KEY"),
    ({}, "no subscription sign-in")])
def test_adapter_stops_a_sign_in_call_that_another_credential_would_sign(account, refused):
    check = adapter.credential(None, {"sign_in": True})
    if refused is None:
        return check(account)
    with pytest.raises(ClaudeTurnError) as failure:
        check(account)
    # A status Freehand does not retry, in words that hold nothing of the account.
    assert failure.value.status == 400 and repr(refused) in str(failure.value)
    assert "No API key is used in its place" in str(failure.value) and "example.invalid" not in str(failure.value)


@pytest.mark.parametrize("account,refused", [
    ({"apiKeySource": "ANTHROPIC_API_KEY", "tokenSource": "none", "apiProvider": "firstParty"}, None),
    ({}, None),                                              # a Claude Code that says nothing: the reply is checked
    (ACCOUNT, "a subscription sign-in"),
    ({"apiKeySource": "apiKeyHelper", "apiProvider": "firstParty"}, "apiKeyHelper"),
    ({"apiKeySource": "ANTHROPIC_API_KEY", "subscriptionType": "Claude Pro"}, "ANTHROPIC_API_KEY"),
    ({"apiKeySource": "none", "tokenSource": "ANTHROPIC_AUTH_TOKEN"}, "none")])
def test_adapter_stops_a_key_call_that_another_credential_would_sign(account, refused):
    check = adapter.credential(None, {})
    if refused is None:
        return check(account)
    with pytest.raises(ClaudeTurnError, match="not with the API key Freehand gave it") as failure:
        check(account)
    assert failure.value.status == 400 and repr(refused) in str(failure.value)


def test_adapter_passes_on_what_claude_code_last_said_of_the_plan():
    assert adapter.plan_of(None) == {} and adapter.plan_of([]) == {}
    first = {"status": "allowed_warning", "rateLimitType": "five_hour"}
    last = {"status": "rejected", "rateLimitType": "five_hour", "resetsAt": 1798761600, "utilization": 1.0,
            "overageStatus": "rejected", "overageDisabledReason": "out_of_credits", "isUsingOverage": False,
            "unifiedRateLimitFallbackAvailable": False, "somethingNew": {"nested": 1}}
    assert adapter.plan_of([first, last]) == {k: v for k, v in last.items()
                                              if k not in ("unifiedRateLimitFallbackAvailable", "somethingNew")}


# Claude Code's answer to its usage request, with the kinds of thing a real one holds beside what Freehand reads.
REPORT = {"rate_limits_available": True, "subscription_type": "max", "session": {"total_cost_usd": 0},
          "rate_limits": {"five_hour": {"utilization": 48, "resets_at": "2026-12-19T18:00:00Z"},
                          "seven_day": {"utilization": 19.5, "resets_at": None},
                          "seven_day_opus": None, "seven_day_sonnet": {"utilization": None, "resets_at": None},
                          "seven_day_oauth_apps": {"utilization": 100, "resets_at": "2026-12-21T09:00:00Z"},
                          "seven_day_cowork": {"utilization": 100, "resets_at": None},
                          "model_scoped": [{"display_name": "Fable", "utilization": 40, "utilization_precise": 40.2,
                                            "resets_at": "2026-12-21T09:00:00.000000+00:00"},
                                           {"display_name": "  Opus\n5.5 ", "utilization": 7.5, "resets_at": None},
                                           {"display_name": "", "utilization": 9}, {"utilization": 9},
                                           {"display_name": "Haiku", "utilization": None}, "Sonnet", None],
                          "weekly_scoped_shares": [{"limit_index": 0, "used_percent_of_weekly": 12}],
                          "amber_cistern": {"utilization": 7}, "usage_credits_settings_path": "/settings/usage",
                          "extra_usage": {"is_enabled": False, "monthly_limit": 5000, "used_credits": 12,
                                          "disabled_reason": "out_of_credits"}}}


def test_adapter_reads_the_plans_windows_from_claude_codes_usage_report():
    read = adapter.plan_of(None, REPORT)
    assert read == {"windows": {"five_hour": {"used": 48, "resets": "2026-12-19T18:00:00Z"},
                                "seven_day": {"used": 19.5}},
                    # The limits it keeps for one model, under its own name for the model; a row that names none
                    # or says nothing of how full it is, is left out.
                    # to a tenth of a percent when Claude Code says so (utilization_precise, 2026-12-21)
                    "models": [{"name": "Fable", "used": 40.2, "resets": "2026-12-21T09:00:00.000000+00:00"},
                               {"name": "Opus 5.5", "used": 7.5}],
                    "extraUsageEnabled": False}
    # The windows it keeps for other products are not read: nothing says they count a request made this way.
    assert "seven_day_oauth_apps" not in json.dumps(read) and "cowork" not in json.dumps(read)
    for odd in ({"rate_limits": {"model_scoped": {"display_name": "Fable", "utilization": 100}}},
                {"rate_limits": {"model_scoped": "Fable"}}, {"rate_limits": {"model_scoped": [["Fable", 100]]}}):
        assert adapter.plan_of(None, odd) == {}
    # What the stream says of extra usage being turned on for the account is kept as it is.
    assert adapter.plan_of([{"status": "allowed", "overageEnabled": True, "somethingElse": 1}]) == {
        "status": "allowed", "overageEnabled": True}
    # Beside what the stream said, when it said anything; and nothing is made of a report that holds nothing.
    stream = {"status": "allowed", "rateLimitType": "five_hour"}
    assert adapter.plan_of([stream], REPORT) == {**stream, **read}
    for empty in (None, {}, {"rate_limits_available": False, "rate_limits": None}, {"rate_limits": []}, "text",
                  {"rate_limits": {"five_hour": {"utilization": "48"}, "extra_usage": {"is_enabled": "no"}}},
                  {"rate_limits": {"five_hour": {"utilization": True}, "seven_day": [100]}}):
        assert adapter.plan_of(None, empty) == {}
    # Amounts of money, the path of the account's settings and whatever else the report holds stay in the adapter.
    kept = json.dumps(read)
    assert "5000" not in kept and "settings" not in kept and "out_of_credits" not in kept and "max" not in kept


def usage_sdk(asked, failure=None):
    """A fake SDK whose single_inference() can also be asked for the plan's usage, as the newer one can."""
    sdk = sign_in_sdk(None)

    async def single_inference(messages, *, tools=(), options=None, server_name="host", on_stream_event=None,
                               prefix_tool_names=True, session_on_disk=False, announcements=None,
                               session_records=None, stop_timeout=5.0, on_process=None, on_account=None,
                               plan_usage=False, accepted_versions=None):
        asked.append(plan_usage)
        if failure:
            error = sdk.SingleInferenceError("You have hit your limit.", 429)
            error.plan_usage = failure if plan_usage else None
            raise error
        out = said()
        out.plan_usage = REPORT if plan_usage else None
        return out
    sdk.single_inference = single_inference
    return sdk


def test_adapter_asks_for_the_plans_usage_with_the_sign_in_only(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    asked = []
    out = asyncio.run(adapter.call(usage_sdk(asked), SIGNING_IN, lambda message: None))
    assert asked == [True] and out["plan"] == adapter.plan_of(None, REPORT)
    out = asyncio.run(adapter.call(usage_sdk(asked), REQUEST, lambda message: None))     # a key has no plan to ask of
    assert asked == [True, False] and "plan" not in out
    # A request that failed says what Claude Code knew of the plan all the same.
    full = {"rate_limits": {"seven_day": {"utilization": 100, "resets_at": "2026-12-21T09:00:00Z"}}}
    with pytest.raises(ClaudeTurnError) as failure:
        asyncio.run(adapter.call(usage_sdk(asked, full), SIGNING_IN, lambda message: None))
    assert failure.value.status == 429 and failure.value.plan == {
        "windows": {"seven_day": {"used": 100, "resets": "2026-12-21T09:00:00Z"}}}
    # An SDK that cannot be asked is not asked, and the call is as it was (sign_in_sdk has no such parameter).
    assert "plan" not in asyncio.run(adapter.call(sign_in_sdk(said()), SIGNING_IN, lambda message: None))


def window(used, resets=None):
    return {"used": used, **({"resets": resets} if resets else {})}


def iso(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + ".000000+00:00"


def test_times_from_claude_code_are_read_in_either_of_its_forms():
    assert claude_turn.moment(1798761600) == 1798761600.0 and claude_turn.moment(0) is None
    for same in ("2026-12-19T18:00:00Z", "2026-12-19T18:00:00+00:00", "2026-12-19T18:00:00.123456789Z",
                 "2026-12-19T23:30:00.5+05:30", "2026-12-19T18:00:00"):
        assert claude_turn.moment(same) == 1797703200.0, same
    for unread in (None, True, "", "soon", [], {"at": 1}):
        assert claude_turn.moment(unread) is None
    # Of the windows that are used up, the one that resets last; one whose reset is not known outlasts the others.
    assert claude_turn.full_window({"windows": {"five_hour": window(100, iso(1000)), "seven_day": window(101, iso(
        9000)), "seven_day_opus": window(99.9, iso(99999))}}) == ("seven_day", 9000.0)
    assert claude_turn.full_window({"windows": {"five_hour": window(100), "seven_day": window(100, iso(9000))}}) == (
        "five_hour", None)
    for none in (None, {}, {"windows": None}, {"windows": {"five_hour": window(99)}}, {"windows": {"five_hour": 100}},
                 {"windows": {"five_hour": {"used": "100"}}}):
        assert claude_turn.full_window(none) is None


OPUS, SONNET, HAIKU, FABLE = "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"


@pytest.mark.parametrize("label,model,counted", [
    ("Opus", OPUS, True), ("Opus", "claude-opus-5-5[1m]", True), ("opus", "opus", True), ("Opus", SONNET, False),
    ("Opus", HAIKU, False), ("Fable", FABLE, True), ("Fable", OPUS, False), ("Claude Fable", FABLE, True),
    # A version in the name has to be the model's own.
    ("Opus 5.5", OPUS, True), ("Opus 4.1", OPUS, False), ("Sonnet 5", SONNET, True), ("Sonnet 4", SONNET, False),
    # Each number as often as the name has it: 5.5 is not 5.0, and a date after the version changes nothing.
    ("Opus 5.5", "claude-opus-5-0", False), ("Opus 5.5", "claude-opus-5-5-20261101", True), ("Opus 5", OPUS, True),
    # A name that is only part of a word is not that word.
    ("Son", SONNET, False),
    # Nothing to compare on one side or the other: the limit is taken to count the request.
    ("Opus", None, True), ("Opus", "", True), ("", OPUS, True), (None, OPUS, True), ("Claude", OPUS, True),
    ("—", HAIKU, True),
])
def test_a_limit_for_some_models_counts_only_the_models_its_name_names(label, model, counted):
    assert claude_turn.names(label, model) is counted
    assert claude_turn.counts(claude_turn.ROW + str(label or ""), model) is counted


@pytest.mark.parametrize("name,models", [
    ("five_hour", {OPUS, SONNET, HAIKU, FABLE}), ("seven_day", {OPUS, SONNET, HAIKU, FABLE}),
    ("seven_day_opus", {OPUS}), ("seven_day_sonnet", {SONNET}), ("model:Fable", {FABLE}),
    # Extra usage, a limit with a new name, and no name at all: no model is assumed to be free of it.
    ("overage", {OPUS, SONNET, HAIKU, FABLE}), ("seven_day_overage_included", {OPUS, SONNET, HAIKU, FABLE}),
    ("something_new", {OPUS, SONNET, HAIKU, FABLE}), (None, {OPUS, SONNET, HAIKU, FABLE}),
])
def test_which_models_each_of_the_plans_limits_counts(name, models):
    assert {model for model in (OPUS, SONNET, HAIKU, FABLE) if claude_turn.counts(name, model)} == models


def test_only_a_limit_that_counts_the_model_is_one_it_has_used_up():
    ends = iso(9000)
    plan = {"windows": {"five_hour": window(48), "seven_day": window(60), "seven_day_opus": window(100, ends)},
            "models": [{"name": "Fable", "used": 100, "resets": iso(5000)}, {"name": "Sonnet", "used": 99},
                       {"name": 7, "used": 100}, "not a row", {"used": 100}]}
    assert claude_turn.full_window(plan, OPUS) == ("seven_day_opus", 9000.0)
    assert claude_turn.full_window(plan, FABLE) == ("model:Fable", 5000.0)
    assert claude_turn.full_window(plan, HAIKU) is None and claude_turn.full_window(plan, SONNET) is None
    # With no model named, every limit counts; and a window for every model is one for each of them.
    assert claude_turn.full_window(plan) == ("seven_day_opus", 9000.0)
    plan["windows"]["five_hour"] = window(100, iso(1000))
    assert claude_turn.full_window(plan, HAIKU) == ("five_hour", 1000.0)
    assert claude_turn.full_window(plan, OPUS) == ("seven_day_opus", 9000.0)     # of the two, the one that ends last
    for unread in ({"models": {"name": "Fable", "used": 100}}, {"models": [{"name": "Fable", "used": True}]},
                   {"models": [{"name": "Fable", "used": "100"}]}, {"windows": [["five_hour", 100]]}, "text"):
        assert claude_turn.full_window(unread, FABLE) is None


def on(agent, model):
    """The person's switch to another model, as /model makes it."""
    agent.cfg["model"] = model


def held_with(agent):
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, None, "none")
    assert failure.value.status == 400
    return failure.value.body


@pytest.mark.parametrize("plan,held,said,free", [
    ({"windows": {"five_hour": window(40), "seven_day_opus": window(100, "2099-01-01T00:00:00Z")}}, OPUS,
     "(the weekly limit for Opus)", [SONNET, HAIKU, FABLE]),
    ({"windows": {"seven_day": window(55), "seven_day_sonnet": window(100)}}, SONNET, "(the weekly limit for Sonnet)",
     [OPUS, HAIKU, FABLE]),
    ({"windows": {"five_hour": window(40)}, "models": [{"name": "Fable", "used": 100}]}, FABLE,
     "(the limit for Fable)", [OPUS, SONNET, HAIKU]),
])
def test_a_limit_for_one_model_holds_back_requests_to_that_model_only(isolated, tmp_path, monkeypatch, plan, held,
                                                                     said, free):
    agent = signing_in(tmp_path, monkeypatch, model=held)
    stub = via(agent).bridge = PlanBridge({**plan, "extraUsageEnabled": True}, *[[text("ok")]] * 5)
    assert agent.provider.send(agent, None, "none")["output"] == [text("ok")]
    refusal = held_with(agent)
    assert f"limit is reached {said}" in refusal and "would be billed as extra usage" in refusal
    assert "that this limit counts" in refusal and len(stub.bodies) == 1
    # Another model is not what that limit counts: the request is the plan's as before, and it is sent.
    for sent, model in enumerate(free, 2):
        on(agent, model)
        assert agent.provider.send(agent, None, "none")["output"] == [text("ok")]
        assert stub.bodies[-1]["model"] == model and len(stub.bodies) == sent
    # Back on the model it does count, the request is held as before: nothing was unsaid by the others.
    on(agent, held)
    assert said in held_with(agent) and len(stub.bodies) == 4
    monkeypatch.setenv(claude_turn.EXTRA_USAGE_SWITCH, "1")
    assert agent.provider.send(agent, None, "none")["output"] == [text("ok")] and stub.bodies[-1]["model"] == held


@pytest.mark.parametrize("limit,billed_on,held,free", [
    ("seven_day_opus", OPUS, [OPUS, "claude-opus-5-5[1m]"], [SONNET, HAIKU, FABLE]),
    ("seven_day_sonnet", SONNET, [SONNET], [OPUS, HAIKU]),
    # A window for every model, extra usage itself, a name Freehand does not know, no name: every model is held.
    ("five_hour", HAIKU, [OPUS, SONNET, HAIKU, FABLE], []),
    ("overage", OPUS, [OPUS, SONNET, HAIKU, FABLE], []),
    ("something_new", SONNET, [OPUS, SONNET, HAIKU, FABLE], []),
    (None, FABLE, [OPUS, SONNET, HAIKU, FABLE], []),
    # Claude Code named a limit that does not count the model it billed: that model is held all the same.
    ("seven_day_opus", HAIKU, [OPUS, HAIKU], [SONNET]),
])
def test_after_a_reply_billed_as_extra_usage_nothing_the_same_limit_counts_follows(isolated, tmp_path, monkeypatch,
                                                                                   limit, billed_on, held, free):
    agent = signing_in(tmp_path, monkeypatch, model=billed_on)
    billed = {"status": "allowed", "isUsingOverage": True, **({"rateLimitType": limit} if limit else {})}
    stub = via(agent).bridge = PlanBridge(billed, *[[text("ok")]] * 8)
    logged = []
    monkeypatch.setattr(agent, "log", logged.append)
    agent.provider.send(agent, None, "none")
    assert logged == [claude_turn.EXTRA_USAGE]
    stub.plan = {"status": "allowed", "isUsingOverage": False}       # what any later reply would carry
    for model in held:
        on(agent, model)
        refusal = held_with(agent)
        assert "was billed as extra usage" in refusal and len(stub.bodies) == 1
        assert (claude_turn.KINDS[limit] in refusal) if limit in claude_turn.FAMILIES else "limit," in refusal
    for sent, model in enumerate(free, 2):
        on(agent, model)
        assert agent.provider.send(agent, None, "none")["output"] == [text("ok")] and len(stub.bodies) == sent
    # A reply from a model the limit does not count says nothing about the limit: the hold stands.
    on(agent, held[0])
    held_with(agent)
    # The person's word sends it; and that reply, within the plan again, ends the hold.
    monkeypatch.setenv(claude_turn.EXTRA_USAGE_SWITCH, "1")
    agent.provider.send(agent, None, "none")
    monkeypatch.delenv(claude_turn.EXTRA_USAGE_SWITCH)
    assert via(agent).extra_usage is False
    assert agent.provider.send(agent, None, "none")["output"] == [text("ok")]


@pytest.mark.parametrize("model,limit", [(OPUS, True), ("claude-opus-5-5[1m]", True), (HAIKU, False),
                                         (SONNET, False)])
def test_a_refusal_beside_a_full_limit_for_other_models_is_an_ordinary_refusal(isolated, tmp_path, monkeypatch,
                                                                               model, limit):
    agent = signing_in(tmp_path, monkeypatch, request_max_retries=0, model=model)
    refused = ClaudeTurnError("Too many requests.", 429)
    refused.plan = {"windows": {"five_hour": window(40), "seven_day_opus": window(100, iso(1797843600))}}
    stub = via(agent).bridge = StubBridge(refused, [text("never")])
    outcome, summary = agent.run_turn(interactive=True)
    assert outcome == "error" and len(stub.bodies) == 1
    assert ("The Claude plan's limit is reached (the weekly limit for Opus)" in summary) is limit
    # Not the plan's refusal: the service's own status and words, under Freehand's own rules for a 429.
    assert limit or ("HTTP 429" in summary and "Too many requests." in summary and "Claude plan" not in summary)


def test_an_error_without_a_usage_report_unsays_nothing(isolated, tmp_path, monkeypatch):
    agent = signing_in(tmp_path, monkeypatch, request_max_retries=0, model=OPUS)
    full = {"windows": {"seven_day_opus": window(100)}, "extraUsageEnabled": True}
    failed = ClaudeTurnError("Overloaded", 529)
    failed.plan = {"status": "allowed", "rateLimitType": "five_hour"}        # the stream's word only
    stub = via(agent).bridge = PlanBridge(full, [text("ok")], failed, [text("never")])
    agent.provider.send(agent, None, "none")
    monkeypatch.setenv(claude_turn.EXTRA_USAGE_SWITCH, "1")
    with pytest.raises(providers.HTTPStatusError):
        agent.provider.send(agent, None, "none")
    monkeypatch.delenv(claude_turn.EXTRA_USAGE_SWITCH)
    assert via(agent).plan == failed.plan and len(stub.bodies) == 2
    assert "(the weekly limit for Opus)" in held_with(agent) and len(stub.bodies) == 2
    # A newer report, even with an error, is what counts from then on.
    failed.plan = {"windows": {"seven_day_opus": window(3)}, "extraUsageEnabled": True}
    stub.outcomes[:0] = [failed]
    monkeypatch.setenv(claude_turn.EXTRA_USAGE_SWITCH, "1")
    with pytest.raises(providers.HTTPStatusError):
        agent.provider.send(agent, None, "none")
    monkeypatch.delenv(claude_turn.EXTRA_USAGE_SWITCH)
    assert via(agent).held(OPUS) is None


def test_extra_usage_the_stream_reports_as_turned_on_holds_like_the_usage_reports_word(isolated, tmp_path,
                                                                                       monkeypatch):
    agent = signing_in(tmp_path, monkeypatch)
    plan = {"status": "allowed", "overageEnabled": True, "windows": {"five_hour": window(100)}}
    stub = via(agent).bridge = PlanBridge(plan, [text("ok")], [text("never")])
    agent.provider.send(agent, None, "none")
    assert "(the five-hour window)" in held_with(agent) and len(stub.bodies) == 1


def test_a_request_extra_usage_would_pay_for_is_held_back_before_it_is_sent(isolated, tmp_path, monkeypatch):
    agent = signing_in(tmp_path, monkeypatch)
    ends = int(time.time()) + 3600
    full = {"windows": {"five_hour": window(100, iso(ends)), "seven_day": window(40)}, "extraUsageEnabled": True}
    stub = via(agent).bridge = PlanBridge(full, [text("the reply that reached the limit")], [text("more")],
                                          [text("after the reset")])
    logged = []
    monkeypatch.setattr(agent, "log", logged.append)
    assert agent.provider.send(agent, None, "none")["output"] == [text("the reply that reached the limit")]
    assert via(agent).plan == full and claude_turn.EXTRA_USAGE not in logged          # nothing was billed as extra
    # The next request is the one extra usage would pay for: refused before anything starts, and not tried again.
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, None, "none")
    said_ = failure.value.body
    assert failure.value.status == 400 and len(stub.bodies) == 1
    assert "limit is reached (the five-hour window)" in said_ and "extra usage is turned on" in said_
    assert time.strftime("resets at %H:%M on %Y-%m-%d", time.localtime(ends)) in said_ and "/usage-credits" in said_
    status, summary = agent.run_turn(interactive=True)
    assert status == "error" and "would be billed as extra usage" in summary and len(stub.bodies) == 1
    # The person's own word lets it go on at that price; and without it, so does the window's end.
    monkeypatch.setenv(claude_turn.EXTRA_USAGE_SWITCH, "1")
    assert agent.provider.send(agent, None, "none")["output"] == [text("more")]
    monkeypatch.delenv(claude_turn.EXTRA_USAGE_SWITCH)
    with pytest.raises(providers.HTTPStatusError):
        agent.provider.send(agent, None, "none")
    monkeypatch.setattr(claude_turn.time, "time", lambda: ends + 1)
    stub.plan = {"windows": {"five_hour": window(2, iso(ends + 18000))}, "extraUsageEnabled": True}
    assert agent.provider.send(agent, None, "none")["output"] == [text("after the reset")]
    assert via(agent).held(agent.cfg["model"]) is None


@pytest.mark.parametrize("plan", [
    {"windows": {"five_hour": window(100, "2099-01-01T00:00:00Z")}, "extraUsageEnabled": False},  # the plan refuses
    {"windows": {"five_hour": window(100, "2099-01-01T00:00:00Z")}},         # not said whether extra usage is on
    {"windows": {"five_hour": window(99.9), "seven_day": window(12)}, "extraUsageEnabled": True},
    {"extraUsageEnabled": True},
])
def test_nothing_is_held_back_while_extra_usage_cannot_pay_for_the_next_request(isolated, tmp_path, monkeypatch,
                                                                              plan):
    agent = signing_in(tmp_path, monkeypatch)
    via(agent).bridge = PlanBridge(plan, [text("ok")], [text("more")])
    assert agent.provider.send(agent, None, "none")["output"] == [text("ok")]
    assert agent.provider.send(agent, None, "none")["output"] == [text("more")]


def test_a_window_whose_end_is_not_known_holds_until_the_person_says_otherwise(isolated, tmp_path, monkeypatch):
    agent = signing_in(tmp_path, monkeypatch)
    stub = via(agent).bridge = PlanBridge({"windows": {"seven_day": window(100)}, "extraUsageEnabled": True},
                                          [text("ok")], [text("more")])
    agent.provider.send(agent, None, "none")
    monkeypatch.setattr(claude_turn.time, "time", lambda: 4102444800.0)                 # however much later
    with pytest.raises(providers.HTTPStatusError) as failure:
        agent.provider.send(agent, None, "none")
    assert "(the weekly limit)" in failure.value.body and "resets at" not in failure.value.body
    assert len(stub.bodies) == 1
    monkeypatch.setenv(claude_turn.EXTRA_USAGE_SWITCH, "1")
    assert agent.provider.send(agent, None, "none")["output"] == [text("more")]


@pytest.mark.parametrize("status,plan,limit", [
    (429, {"windows": {"seven_day": window(100, "2026-12-21T09:00:00Z")}, "extraUsageEnabled": False}, True),
    (429, {"windows": {"seven_day": window(63)}, "extraUsageEnabled": False}, False),      # limited for another reason
    (500, {"windows": {"seven_day": window(100)}, "extraUsageEnabled": False}, False),     # not the plan's refusal
])
def test_a_refusal_with_a_window_used_up_is_said_as_the_plans_limit(isolated, tmp_path, monkeypatch, status, plan,
                                                                    limit):
    agent = signing_in(tmp_path, monkeypatch, request_max_retries=0)
    refused = ClaudeTurnError("You have hit your limit.", status)
    refused.plan = plan
    stub = via(agent).bridge = StubBridge(refused, [text("never")])
    outcome, summary = agent.run_turn(interactive=True)
    assert outcome == "error" and len(stub.bodies) == 1
    assert ("The Claude plan's limit is reached (the weekly limit)" in summary) is limit
    if limit:
        assert time.strftime("resets at %H:%M on %Y-%m-%d", time.localtime(1797843600)) in summary
        assert "use an API key in its place" in summary
    else:
        assert f"HTTP {status}" in summary
    # What Claude Code knew of the plan when it failed is what /usage then shows.
    assert via(agent).plan == plan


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
                               prefix_tool_names=True, session_on_disk=False, announcements=None,
                               session_records=None, stop_timeout=5.0, on_process=None, on_account=None,
                               accepted_versions=None):
        calls.append((messages, {"options": options, "prefix_tool_names": prefix_tool_names,
                                 "session_on_disk": session_on_disk, "announcements": announcements,
                                 "session_records": session_records, "on_account": on_account}))
        return reply() if callable(reply) else reply
    sdk.single_inference = single_inference
    sdk.ClaudeAgentOptions = lambda **options: SimpleNamespace(**options)
    return sdk


def said(announcements=(), source="none", limits=()):
    return SimpleNamespace(content=[{"type": "text", "text": "ok"}], stop_reason="end_turn", model="m",
                           usage={"input_tokens": 1}, result_subtype="success", appended_text=None,
                           init={"apiKeySource": source}, rate_limits=list(limits), announcements=list(announcements),
                           claude_code_version=RUNTIME)


def test_adapter_sign_in_options_name_no_credential(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    sdk = sign_in_sdk(said())
    made = adapter.options(sdk, SIGNING_IN)
    assert made.env == {**adapter.SIGN_IN_ENV, "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096",
                        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"}
    assert made.env["DISABLE_AUTOUPDATER"] == "1"            # nor does it update itself under the person's sign-in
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
        "model": "m", "ended": "success", "plan": limit, "runtime_version": RUNTIME, "runtime_tested": True}
    (_, sent), = sdk.calls
    # A session file in Claude Code's own directory (no store, so the SDK copies no credential), Freehand's own tool
    # names, and Claude Code's notes about its surroundings carried from call to call.
    assert (sent["session_on_disk"], sent["prefix_tool_names"], sent["announcements"]) == (True, False, ())
    # The record of that file is in Freehand's own folder, never in theirs; and what Claude Code says of the
    # credential as it starts is checked too.
    assert sent["session_records"] == claude_turn.records_dir() and str(tmp_path / "their-claude") not in (
        sent["session_records"])
    sent["on_account"](ACCOUNT)
    with pytest.raises(ClaudeTurnError, match="would sign this request with 'ANTHROPIC_API_KEY'"):
        sent["on_account"]({**ACCOUNT, "apiKeySource": "ANTHROPIC_API_KEY"})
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
    old = fake_sdk(lambda errors: said())                    # an SDK that keeps no record of its session files
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    old.ClaudeAgentOptions = lambda **options: SimpleNamespace(**options)

    async def without_records(messages, *, tools=(), options=None, session_on_disk=False, **more):
        old.calls.append(messages)
    old.single_inference = without_records
    for request in (SIGNING_IN, REQUEST):                    # either route: nothing is sent another way
        with pytest.raises(ClaudeTurnError) as failure:
            asyncio.run(adapter.call(old, request, lambda message: None))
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
    assert "announcements" not in key_route.calls[0][1] and told == told[-adapter.TOLD:]


def test_adapter_lists_only_the_models_claude_code_names(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", signed_in_claude(tmp_path, SUBSCRIBER))
    handshake = {"claude_code_version": RUNTIME, "account": ACCOUNT, "models": [
        {"value": "default", "resolvedModel": "claude-opus-5-5", "supportsAdaptiveThinking": True,
         "supportedEffortLevels": ["low", "high"], "supportsThinkingOff": False},
        {"value": "opus", "resolvedModel": "claude-opus-5-5"},                 # the same model under another name
        {"value": "haiku", "resolvedModel": "claude-haiku-5-5"}, {"value": "nameless"}, {"resolvedModel": 7}]}
    opened = []

    class Client:
        def __init__(self, options):
            opened.append(options)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *error):
            return False

        async def get_server_info(self):
            return handshake

    sdk = sign_in_sdk(said())
    sdk.ClaudeSDKClient = Client
    listed = asyncio.run(adapter.models(sdk, {"sign_in": True, "claude_config_dir": None, "workdir": None}))
    assert listed == {"runtime_version": RUNTIME, "models": [
        {"id": "claude-opus-5-5", "efforts": ["low", "high"], "adaptive_thinking": True, "thinking_off": False},
        {"id": "claude-haiku-5-5", "efforts": [], "adaptive_thinking": False, "thinking_off": False}]}
    # Claude Code was asked how it is signed in first, and started with nothing to do: no tools, no session kept.
    assert (tmp_path / "status-environment.json").exists() and opened[0].tools == []
    assert opened[0].extra_args == {"no-session-persistence": None} and opened[0].model is None
    assert sdk.calls == []                                   # no model request
    # A Claude Code that would use another credential lists nothing.
    handshake["account"] = {**ACCOUNT, "apiKeySource": "ANTHROPIC_API_KEY"}
    with pytest.raises(ClaudeTurnError, match="would sign"):
        asyncio.run(adapter.models(sdk, {"sign_in": True, "claude_config_dir": None, "workdir": None}))


def test_freehand_asks_claude_code_for_models_on_the_sign_in_route_only(isolated, tmp_path, monkeypatch):
    seen = []

    class Listing:
        def request(self, operation, data, **how):
            seen.append((operation, data))
            return {"models": [{"id": "claude-haiku-5-5"}], "runtime_version": RUNTIME}

        def close(self):
            seen.append("closed")

    monkeypatch.setattr(claude_turn, "Bridge", Listing)
    signed = {"provider": "claude-agent", "auth": "claude_code", "workdir": str(tmp_path)}
    with pytest.raises(ClaudeTurnError) as failure:          # off: nothing is started
        claude_turn.models(signed)
    assert str(failure.value) == claude_turn.SIGN_IN_OFF and seen == []
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    assert claude_turn.models(signed)["models"] == [{"id": "claude-haiku-5-5"}]
    assert seen == [("models", {"sign_in": True, "workdir": str(tmp_path),
                                "claude_config_dir": os.environ["CLAUDE_CONFIG_DIR"], "approved_version": None}),
                    "closed"]
    with pytest.raises(ClaudeTurnError, match="for its own sign-in only"):       # with a key, the API lists them
        claude_turn.models({"provider": "claude-agent"})
    assert len(seen) == 2


class BlockingSDK:
    """A fake SDK whose single_inference() runs until it is cancelled, as a call that waits for the model does."""

    def __init__(self):
        self.started, self.cancelled = [], []
        self.SingleInferenceError = self.InferenceBoundaryError = type("SingleInferenceError", (Exception,), {})
        self.ClaudeCodeVersionError = type("ClaudeCodeVersionError", (self.SingleInferenceError,), {})
        self.TESTED_CLAUDE_CODE_VERSIONS = (RUNTIME,)
        self.HostTool = lambda name, description, schema: name
        self.ClaudeAgentOptions = lambda **options: SimpleNamespace(**options)

        async def claude_code_version(cli_path=None, env=None):
            return RUNTIME
        self.claude_code_version = claude_code_version

        async def single_inference(messages, *, session_records=None, on_process=None, accepted_versions=None,
                                   **more):
            self.started.append(messages[0]["content"])
            on_process(4242)
            try:
                await asyncio.sleep(600)
            except asyncio.CancelledError:
                self.cancelled.append(messages[0]["content"])        # where the SDK stops Claude Code and tidies up
                raise
        self.single_inference = single_inference


def test_adapter_stops_the_call_in_flight_when_told_and_when_its_input_ends(isolated, tmp_path, monkeypatch):
    sdk = BlockingSDK()
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", sys.executable)
    read, write = os.pipe()
    monkeypatch.setattr(sys, "stdin", os.fdopen(read))
    out, said, done = os.fdopen(write, "w"), [], threading.Event()

    def serve():
        asyncio.run(adapter.serve(said.append))
        done.set()

    def send(**request):
        out.write(json.dumps(request) + "\n")
        out.flush()

    def wait_for(found):
        deadline = time.monotonic() + 20
        while not found() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert found(), said

    threading.Thread(target=serve, daemon=True).start()
    send(operation="call", id=1, **{**REQUEST, "messages": [{"role": "user", "content": "first"}]})
    wait_for(lambda: {"id": 1, "runtime": 4242} in said)
    send(operation="stop", id=9)                             # of a call that is not the one running: it goes on
    send(operation="call", id=2, **REQUEST)                  # one call at a time
    wait_for(lambda: len(said) == 3)
    assert said[1] == {"id": 9, "stopped": True} and said[2]["id"] == 2 and "another call" in said[2]["error"]
    assert sdk.cancelled == []
    send(operation="stop", id=1)
    wait_for(lambda: {"id": 1, "stopped": True} in said)
    assert sdk.cancelled == ["first"]                        # said only once the SDK has stopped Claude Code
    send(operation="call", id=3, **{**REQUEST, "messages": [{"role": "user", "content": "second"}]})
    wait_for(lambda: {"id": 3, "runtime": 4242} in said)
    out.close()                                              # Freehand is gone
    assert done.wait(20) and sdk.cancelled == ["first", "second"]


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


class Stalling(FakeAnthropic):
    """Streams the beginning of its first reply, then holds the rest of it until released."""

    def __init__(self, script, usage=None):
        super().__init__(script, usage)
        self.streaming, self.release, self.stalled = threading.Event(), threading.Event(), False

    def events(self, blocks, stop, model, details=None):
        for number, event in enumerate(super().events(blocks, stop, model, details)):
            if number == 3 and not self.stalled:           # the first block's text has gone out
                self.stalled = True
                self.streaming.set()
                self.release.wait(60)
            yield event


class Run:
    """A Freehand session on the claude-agent provider, whose model requests land on a scripted Messages API."""

    def __init__(self, tmp_path, monkeypatch, script, usage=None, **config):
        self.server = config.pop("server", FakeAnthropic)(script, usage)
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
        log = Path(self.agent.cfg["workdir"]) / "log.txt"
        return log.read_text().split() if log.exists() else []

    def logged(self):
        log = self.agent.log_dir / "harness.log"
        return log.read_text() if log.exists() else ""

    @property
    def bridge(self):
        return via(self.agent).bridge

    def in_background(self, prompt):
        """A turn in another thread, as the interface runs one: the worker, and where its outcome goes."""
        outcome = []

        def turn():
            try:
                outcome.append(self.agent.submit(prompt))
            except Cancelled:
                outcome.append("cancelled")

        worker = threading.Thread(target=turn)
        worker.start()
        return worker, outcome

    def runtime(self):
        """Claude Code's process id, once the call in flight has started it."""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            pid = getattr(self.bridge, "runtime", None)
            if pid:
                return pid
            time.sleep(0.02)
        raise AssertionError("Claude Code was not started")

    def close(self):
        self.agent.provider.close()
        self.server.close()


@pytest.fixture
def run(native, tmp_path, monkeypatch):
    runs = []

    def start(script, usage=None, where=None, **config):
        runs.append(Run(tmp_path / where if where else tmp_path, monkeypatch, script, usage, **config))
        return runs[-1]
    yield start
    for one in runs:
        one.close()


def held_reply(reply):
    """A script entry that keeps its request waiting until released, and says when the request has arrived."""
    arrived, release = threading.Event(), threading.Event()

    def held(body):
        arrived.set()
        release.wait(60)
        return reply
    return held, arrived, release


def conversation(messages):
    """A request's conversation in one shape, whichever provider wrote it: without cache marks, and with user
    messages that follow one another read as the one turn the API makes of them (a note Freehand keeps as a system
    message is user text to Claude Code)."""
    out = []
    for message in messages:
        role = "user" if message["role"] == "system" else message["role"]
        content = message["content"]
        blocks = [{k: v for k, v in block.items() if k != "cache_control"}
                  for block in ([{"type": "text", "text": content}] if isinstance(content, str) else content)]
        if out and out[-1]["role"] == role == "user":
            out[-1]["content"] += blocks
        else:
            out.append({"role": role, "content": blocks})
    return out


def unmarked(value):
    """A part of a request without its cache marks, which are Claude Code's to place."""
    if isinstance(value, list):
        return [unmarked(item) for item in value]
    if isinstance(value, dict):
        return {k: unmarked(v) for k, v in value.items() if k != "cache_control"}
    return value


def extends(requests, system_from=0):
    """Each request begins with exactly what the one before it held: the same system blocks and tools, and the earlier
    conversation unchanged. That is what lets a prompt cache written by one request be read by the next."""
    for before, after in zip(requests, requests[1:]):
        assert unmarked(after["system"])[system_from:] == unmarked(before["system"])[system_from:]
        assert unmarked(after["tools"]) == unmarked(before["tools"])
        old, new = conversation(before["messages"]), conversation(after["messages"])
        # The person's turns that follow one another are one turn to the API, so the last one may have grown.
        last, same = old[-1], new[len(old) - 1]
        assert new[:len(old) - 1] == old[:-1] and same["role"] == last["role"]
        assert same["content"][:len(last["content"])] == last["content"]
        assert json.dumps(new) != json.dumps(old)


def check_requests(run, prompt=None):
    """Every request the service received is one Freehand asked for, with Freehand's prompt, tools and conversation."""
    assert len(run.requests) == len(run.asked)
    assert set(run.server.paths) <= {"/v1/messages?beta=true"}
    for request, body in zip(run.requests, run.asked):
        system = [block["text"] for block in request["system"]]
        assert system[0].startswith("x-anthropic-billing-header") and system[1:] == [IDENTITY, body["system"]]
        # Freehand's tools under Freehand's own names, with its descriptions and schemas, and nothing beside them.
        assert unmarked(request["tools"]) == body["tools"]
        assert {message["role"] for message in request["messages"]} <= {"user", "assistant"}
        assert conversation(request["messages"]) == conversation(body["messages"])
        assert request["model"] == body["model"] and request["max_tokens"] == body["max_tokens"]
        assert "context_management" not in request and "tool_choice" not in request
        assert not any(phrase in json.dumps(request["messages"]) for phrase in NATIVE_FOLLOW_UPS)
    if prompt is not None:
        assert all(body["system"] == prompt for body in run.asked)


def own_directory():
    """Freehand's own Claude Code directory, which the key route uses."""
    return Path(os.environ["FREEHAND_HOME"]) / "claude-agent"


def session_files(directory):
    return sorted(Path(directory).rglob("*.jsonl"))


def records():
    """Freehand's records of session files: one for each call that is running."""
    return sorted(Path(claude_turn.records_dir()).glob("*.json"))


def record_folder():
    """Everything in the folder of those records, the note of each call's Claude Code process included."""
    folder = Path(claude_turn.records_dir())
    return sorted(folder.iterdir()) if folder.exists() else []


def nothing_left_behind(root=None):
    """No session of Claude Code's own, no record of one and no sign-in file: the conversation exists in Freehand's
    transcript only. The person's own Claude Code directory is not touched at all."""
    own = own_directory()
    files = [p.relative_to(own).as_posix() for p in own.rglob("*") if p.is_file()]
    assert not [f for f in files if f.endswith(".jsonl") or "credentials" in f or f.startswith("projects/")]
    assert record_folder() == []
    assert list(Path(os.environ["CLAUDE_CONFIG_DIR"]).iterdir()) == []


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
    assert [tool["name"] for tool in one.requests[0]["tools"]] == ["bash"]
    # Freehand sends a model that predates adaptive thinking no thinking field; Claude Code is told to keep it off.
    assert all(request["thinking"] == {"type": "disabled"} for request in one.requests)
    items = transcript(one.session)
    assert [(b["name"], b["id"]) for i in items if i["role"] == "assistant" for b in i["content"]
            if b["type"] == "tool_use"] == [("bash", "toolu_bash_1"), ("bash", "toolu_bash_2"),
                                            ("bash", "toolu_bash_3")]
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
    # Claude Code's own tools, and the name an earlier version gave Freehand's: none of them is a tool here.
    one = run([[tool_use("Bash", 1, command="touch native.txt"), tool_use(OLD_PREFIX + "missing", 2, x=1),
                tool_use("Write", 3, file_path="written.txt", content="x"),
                tool_use(OLD_PREFIX + "bash", 4, command="touch prefixed.txt")], [text("Understood.")]])
    assert one.agent.submit("Use your own tools.") == ("replied", "Understood.")
    assert len(one.requests) == 2 and list((one.root / "work").iterdir()) == []
    check_requests(one)
    results = [b for m in one.requests[1]["messages"] for b in m["content"] if b["type"] == "tool_result"]
    assert [b["content"] for b in results] == ["unknown tool Bash", f"unknown tool {OLD_PREFIX}missing",
                                               "unknown tool Write", f"unknown tool {OLD_PREFIX}bash"]
    assert one.agent.meta["bash_calls"] == 0
    nothing_left_behind()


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
    nothing_left_behind()                         # after failures as after replies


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


def test_stopping_during_a_reply_asks_claude_code_to_leave_and_runs_nothing(run):
    held, arrived, release = held_reply([bash(1, "echo late >> log.txt")])
    one = run([held, [text("After the stop.")]])
    worker, outcome = one.in_background("Do it.")
    assert arrived.wait(60)
    bridge, adapter_process, runtime = one.bridge, one.bridge.process, one.runtime()
    # While the call runs: Claude Code, one session file in Freehand's own directory, and Freehand's record of it.
    assert alive(runtime) and len(session_files(own_directory())) == 1 and len(records()) == 1
    began = time.monotonic()
    one.agent.cancel()
    worker.join(30)
    took = time.monotonic() - began
    release.set()
    assert outcome == ["cancelled"] and took < 6
    # Asked, not killed: the adapter is the same process, Claude Code is gone, and so are the file and the record.
    assert bridge.last_stop == "asked" and bridge.last_runtime == runtime and not alive(runtime)
    assert bridge.process is adapter_process and adapter_process.poll() is None
    nothing_left_behind()
    assert one.ran() == []
    assert one.agent.submit("Hello again.") == ("replied", "After the stop.")
    assert one.bridge.process is adapter_process
    assert len(one.requests) == 2 and one.ran() == []
    assert "echo late" not in json.dumps(one.requests[1]["messages"])
    nothing_left_behind()


def test_stopping_while_the_reply_streams_keeps_none_of_it(run):
    one = run([[text("The beginning of an answer"), bash(1, "echo late >> log.txt")], [text("After the stop.")]],
              server=Stalling)
    shown = []
    one.agent._on_stream = lambda name, data: shown.append((name, data))
    worker, outcome = one.in_background("Do it.")
    assert one.server.streaming.wait(60)
    deadline = time.monotonic() + 30
    while ("response.output_text.delta", {"delta": "The beginning of an answer"}) not in shown:
        assert time.monotonic() < deadline               # the person was reading it as it came
        time.sleep(0.02)
    runtime = one.runtime()
    one.agent.cancel()
    worker.join(30)
    one.server.release.set()
    assert outcome == ["cancelled"] and one.bridge.last_stop == "asked" and not alive(runtime)
    nothing_left_behind()
    # The half of a reply is no reply: the command in it never ran, and the transcript holds no tool call of it.
    assert one.ran() == [] and [item["role"] for item in transcript(one.session)] == ["user"]
    assert one.agent.submit("Hello again.") == ("replied", "After the stop.")
    assert len(one.requests) == 2 and one.ran() == []
    check_requests(one)


def test_stopping_during_a_command_does_not_run_it_again(run):
    one = run([[bash(1, "echo started >> log.txt; sleep 60; echo finished >> log.txt")], [text("Carried on.")]])
    worker, outcome = one.in_background("Run the slow thing.")
    deadline = time.monotonic() + 60
    while one.ran() != ["started"] and time.monotonic() < deadline:
        time.sleep(0.05)
    # The command is Freehand's, and Claude Code left when its reply ended: there is nothing of it to stop.
    assert one.bridge.runtime is None and one.bridge.process.poll() is None
    nothing_left_behind()
    one.agent.cancel()
    worker.join(30)
    assert outcome == ["cancelled"] and one.ran() == ["started"]
    assert one.agent.submit("Carry on.") == ("replied", "Carried on.")
    # The call is in the history with the result Freehand gave it; it was not run a second time.
    assert len(one.requests) == 2 and one.ran() == ["started"]
    check_requests(one)
    results = [b for m in one.requests[1]["messages"] for b in m["content"] if b["type"] == "tool_result"]
    assert len(results) == 1 and results[0]["tool_use_id"] == "toolu_bash_1"
    nothing_left_behind()


def test_a_reply_that_takes_too_long_is_stopped_the_same_way(run):
    held, arrived, release = held_reply([text("too late")])
    one = run([held, [text("In time.")]], stream_idle_timeout_ms=2500, stream_max_retries=1)
    try:
        assert one.agent.submit("Do it.") == ("replied", "In time.")
    finally:
        release.set()
    # Freehand's own second attempt is the only other request: Claude Code tried nothing again.
    assert len(one.requests) == len(one.asked) == 2 and one.bridge.last_stop == "asked"
    assert not alive(one.bridge.last_runtime)
    assert "too late" not in json.dumps(transcript(one.session))
    nothing_left_behind()


def test_an_adapter_that_cannot_answer_is_killed_and_what_it_left_is_removed(run, monkeypatch):
    monkeypatch.setattr(claude_turn, "STOP_WAIT", 1.5)
    monkeypatch.setattr(claude_turn, "LEAVE_WAIT", 1.5)
    held, arrived, release = held_reply([bash(1, "echo late >> log.txt")])
    one = run([held, [text("After the stop.")]])
    worker, outcome = one.in_background("Do it.")
    assert arrived.wait(60)
    bridge, adapter_process, runtime = one.bridge, one.bridge.process, one.runtime()
    left, = session_files(own_directory())
    os.kill(adapter_process.pid, signal.SIGSTOP)         # it can neither hear the stop nor tidy up after itself
    began = time.monotonic()
    one.agent.cancel()
    worker.join(60)
    release.set()
    assert outcome == ["cancelled"] and time.monotonic() - began < 15
    # The fallback: told to terminate, then killed, the whole group; seen gone; and the file it left swept away.
    assert bridge.last_stop == "killed" and bridge.process is None and bridge.gone is True
    assert adapter_process.poll() is not None and gone(runtime) and not left.exists()
    nothing_left_behind()
    assert one.agent.submit("Hello again.") == ("replied", "After the stop.")
    assert len(one.requests) == 2 and one.ran() == []
    nothing_left_behind()


def test_an_adapter_killed_during_a_call_is_replaced_and_its_session_file_removed(run):
    held, arrived, release = held_reply([text("never read")])
    one = run([held, [text("Second attempt.")]], stream_max_retries=1)
    worker, outcome = one.in_background("Do it.")
    assert arrived.wait(60)
    lost, runtime = one.bridge.process, one.runtime()
    left, = session_files(own_directory())
    os.killpg(lost.pid, signal.SIGKILL)                  # the adapter and Claude Code with it: nobody tidies up
    worker.join(60)
    release.set()
    # No answer came at all, which Freehand may try again; the retry is its own, and the only other request.
    assert outcome == [("replied", "Second attempt.")] and len(one.requests) == len(one.asked) == 2
    assert one.bridge.process.pid != lost.pid and gone(runtime) and not left.exists()
    nothing_left_behind()


def test_a_session_file_orphaned_by_a_killed_freehand_is_removed_by_the_next_one(run, monkeypatch):
    held, arrived, release = held_reply([text("never read")])
    one = run([held, [text("Back again.")]], stream_max_retries=0)
    worker, outcome = one.in_background("Do it.")
    assert arrived.wait(60)
    left, = session_files(own_directory())
    record, = records()
    with monkeypatch.context() as killed:
        # As when Freehand itself is killed with everything it started: no code of its own runs afterwards.
        killed.setattr(Bridge, "sweep", lambda self: [])
        os.killpg(one.bridge.process.pid, signal.SIGKILL)
        worker.join(60)
    release.set()
    assert outcome and outcome[0][0] == "error"
    assert left.exists() and record.exists() and record.stem == left.stem
    # The record holds nothing of the conversation: where the file is, how long it was, and a digest.
    kept = json.loads(record.read_text())
    assert set(kept) == {"version", "session", "made_folder", "size", "sha256", "pid", "created"}
    assert "Do it." not in record.read_text() and record.stat().st_mode & 0o077 == 0
    # A new Freehand on the same session: its adapter finds the record as it starts, and removes the file.
    again = one.reopened()
    assert again.submit("Still there?") == ("replied", "Back again.")
    assert not left.exists() and claude_turn.SWEPT.format(count=1) in one.logged()
    nothing_left_behind()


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
               [text("Third, directly.")], [text("Fourth, through Claude Code again.")]],
              provider="anthropic", model="claude-opus-5-5")
    assert type(one.agent.provider) is providers.Anthropic
    assert one.agent.submit("One.") == ("replied", "First, directly.")
    one.agent.switch_api("claude-opus-5-5", "claude-agent")
    assert type(one.agent.provider) is providers.ClaudeAgent
    assert one.agent.submit("Two.") == ("replied", "Second, through Claude Code.")
    one.agent.switch_api("claude-opus-5-5", "anthropic")
    assert one.agent.submit("Three.") == ("replied", "Third, directly.")
    assert len(one.requests) == 5 and one.ran() == ["direct", "through"]
    # Both providers read and write the same transcript, so each request holds the same history however it was made:
    # the last direct request begins with exactly what the last request through Claude Code held.
    direct, through = one.requests[4], one.requests[3]
    assert isinstance(direct["system"], str) or len(direct["system"]) < 3      # no Claude Code blocks on this one
    assert [block["text"] for block in through["system"]][1:] == [IDENTITY, one.agent.prompt]
    shared = conversation(through["messages"])
    assert conversation(direct["messages"])[:len(shared)] == shared and len(shared) == 7
    # Nothing was converted and nothing left out: the signed reasoning is still there, and the model is told nothing.
    assert shared[1]["content"][0] == {"type": "thinking", "thinking": "plan", "signature": "c2lnMQ=="}
    assert "was converted" not in json.dumps(one.requests) and "could not be carried over" not in json.dumps(
        transcript(one.session))
    assert [b["name"] for i in transcript(one.session) if i["role"] == "assistant" for b in i["content"]
            if b["type"] == "tool_use"] == ["bash", "bash"]
    # The same move by the session's settings, between two runs of Freehand.
    config = one.session / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "provider": "claude-agent"}))
    again = one.reopened()
    assert type(again.provider) is providers.ClaudeAgent
    assert again.submit("Four.") == ("replied", "Fourth, through Claude Code again.")
    last = conversation(one.requests[5]["messages"])
    assert last[:len(conversation(direct["messages"]))] == conversation(direct["messages"])
    nothing_left_behind()


def test_the_history_moves_to_and_from_another_api_as_the_anthropic_providers_does():
    items = [{"role": "user", "content": [{"type": "text", "text": "Run it."}]},
             {"role": "assistant", "content": [thinking("plan", "c2lnMQ=="), text("Running."),
                                               tool_use("bash", 1, command="echo hi")]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_bash_1", "content": "hi"}]},
             {"role": "assistant", "content": [text("Done.")]}]
    for other in ("openai-responses", "openai-chat", "copilot"):
        there = providers.convert(copy.deepcopy(items), "claude-agent", other)
        assert there == providers.convert(copy.deepcopy(items), "anthropic", other) and there
        back = providers.convert(copy.deepcopy(there), other, "claude-agent")
        assert back == providers.convert(copy.deepcopy(there), other, "anthropic") and back
        assert "toolu_bash_1" in json.dumps(back) and "echo hi" in json.dumps(back)
    # Between the two that share the format nothing is touched, signed reasoning included.
    assert providers.convert(items, "anthropic", "claude-agent") is items
    assert providers.convert(items, "claude-agent", "anthropic") is items
    assert providers.convert(items, "claude-agent", "no-such-provider") is None


HOST = r"""
import sys
from pathlib import Path
from freehand.runtime.agent import Agent
agent = Agent(Path(sys.argv[1]))
agent.start()
agent.submit("Do it.")
"""


def children(pid):
    listed = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    return [int(line.split()[0]) for line in listed.splitlines() if line.split()[1:] == [str(pid)]]


@pytest.mark.parametrize("ended", ["freehand is killed", "the adapter is told to terminate"])
def test_an_adapter_left_alone_stops_claude_code_and_tidies_up_by_itself(native, tmp_path, ended):
    held, arrived, release = held_reply([text("never read")])
    server = FakeAnthropic([held])
    session = make_session(tmp_path, server.url, provider="claude-agent", api_key_env="ANTHROPIC_API_KEY",
                           model="claude-sonnet-5-5", shell_environment_policy={"inherit": "core"},
                           stream_max_retries=0, request_max_retries=0)
    # A Freehand of its own process, which this test can kill outright.
    host = subprocess.Popen([sys.executable, "-c", HOST, str(session)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert arrived.wait(60)
        record, = records()
        adapter_pid = json.loads(record.read_text())["pid"]
        started = children(adapter_pid)
        assert alive(adapter_pid) and started and len(session_files(own_directory())) == 1
        if ended == "freehand is killed":
            host.kill()                              # no code of Freehand's runs: the adapter's input just ends
            host.wait(timeout=30)
        else:
            os.kill(adapter_pid, signal.SIGTERM)
        assert gone(adapter_pid, 20) and all(gone(pid, 10) for pid in started)
        nothing_left_behind()
    finally:
        release.set()
        host.kill()
        host.wait(timeout=30)
        server.close()


def test_what_a_killed_freehand_left_is_tidied_by_the_next_one_on_any_provider(native, tmp_path, monkeypatch):
    held, arrived, release = held_reply([text("never read")])
    server = FakeAnthropic([held])
    session = make_session(tmp_path, server.url, provider="claude-agent", api_key_env="ANTHROPIC_API_KEY",
                           model="claude-sonnet-5-5", shell_environment_policy={"inherit": "core"},
                           stream_max_retries=0, request_max_retries=0)
    host = subprocess.Popen([sys.executable, "-c", HOST, str(session)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    runtime = None
    try:
        assert arrived.wait(60)
        record, = records()
        adapter_pid = json.loads(record.read_text())["pid"]
        runtime, = children(adapter_pid)
        left, = session_files(own_directory())
        # Freehand and its adapter at once, outright: no code of theirs runs, and nobody tells Claude Code.
        os.kill(host.pid, signal.SIGKILL)
        os.kill(adapter_pid, signal.SIGKILL)
        host.wait(timeout=30)
        assert gone(adapter_pid, 10)
        time.sleep(1)
        # It does not notice by itself: still at its request, with the session file and Freehand's record of it.
        assert alive(runtime) and left.exists() and len(records()) == 1
        # The next Freehand is on another provider altogether, and tidies up all the same.
        monkeypatch.setattr(claude_turn, "TIDIED", False)
        other = Agent(make_session(tmp_path / "other", "http://127.0.0.1:1"))
        other.log_to_stderr = False
        other.start()
        assert other.provider.name != providers.CLAUDE_AGENT
        for thread in tidying():
            thread.join(60)
        assert gone(runtime, 10) and not left.exists()
        release.set()
        time.sleep(2)                                # the time in which it would have written the session again
        nothing_left_behind()
        log = (other.log_dir / "harness.log").read_text()
        assert claude_turn.STOPPED.format(count=1) in log and claude_turn.SWEPT.format(count=1) in log
        assert len(server.requests) == 1
    finally:
        release.set()
        host.kill()
        host.wait(timeout=30)
        if runtime and alive(runtime):
            os.kill(runtime, signal.SIGKILL)
        server.close()


def test_two_sessions_at_once_stay_apart(run):
    held, arrived, release = held_reply([bash(1, "echo first >> log.txt")])
    a = run([held, [text("First done.")]], where="a")
    # The same folder, so the same project in Claude Code's directory: the harder case.
    b = run([[bash(1, "echo second >> log.txt")], [text("Second done.")]], where="b", workdir=a.agent.cfg["workdir"])
    worker, outcome = a.in_background("The first session's task.")
    assert arrived.wait(60)
    waiting, = session_files(own_directory())
    # While the first waits for its reply, the second runs a whole turn, with a Claude Code of its own.
    assert b.agent.submit("The second session's task.") == ("replied", "Second done.")
    assert session_files(own_directory()) == [waiting] and len(records()) == 1
    assert a.bridge.process.pid != b.bridge.process.pid and a.bridge.process.poll() is None
    release.set()
    worker.join(60)
    assert outcome == [("replied", "First done.")]
    for one, other in ((a, "The second session's task."), (b, "The first session's task.")):
        check_requests(one, one.agent.prompt)
        assert len(one.requests) == 2 and other not in json.dumps(one.requests)
        assert other not in json.dumps(transcript(one.session))
    assert a.ran() == ["second", "first"]
    nothing_left_behind()
    # Stopping one leaves the other's adapter and its work alone.
    a.agent.provider.close()
    assert a.bridge.process is None and b.bridge.process.poll() is None


def test_a_long_conversation_is_sent_whole_and_each_request_extends_the_last(run):
    turns, script = 10, []
    for n in range(turns):
        script += [[thinking(f"step {n}", f"c2lnbmF0dXJl{n:04d}"), bash(2 * n, f"echo {n} >> log.txt; echo out-{n}"),
                    bash(2 * n + 1, f"echo also-{n}")], [text(f"Answer {n}.")]]
    one = run(script, model="claude-opus-5-5")
    for n in range(turns):
        assert one.agent.submit(f"Question {n}.") == ("replied", f"Answer {n}.")
    assert len(one.requests) == one.agent.meta["model_calls"] == 2 * turns
    assert one.ran() == [str(n) for n in range(turns)] and one.agent.meta["bash_calls"] == 2 * turns
    check_requests(one, one.agent.prompt)
    # Nothing is summarised, dropped or reordered on the way: every request holds all that went before, unchanged.
    extends(one.requests)
    last = [block for message in one.requests[-1]["messages"] for block in message["content"]]
    assert [b["signature"] for b in last if b["type"] == "thinking"] == [f"c2lnbmF0dXJl{n:04d}" for n in range(turns)]
    assert [b["id"] for b in last if b["type"] == "tool_use"] == [f"toolu_bash_{n}" for n in range(2 * turns)]
    assert [b["tool_use_id"] for b in last if b["type"] == "tool_result"] == [f"toolu_bash_{n}"
                                                                              for n in range(2 * turns)]
    nothing_left_behind()


def test_requests_extend_one_another_after_the_model_views_pictures(run):
    add = ("import base64, json, os, sys; p = os.environ['FREEHAND_SESSION'] + '/transcript.json'; "
           "d = json.load(open(p)); "
           "d['items'] += [{'role': 'user', 'content': [{'type': 'text', 'text': 'Picture %d.' % n}, {'type': 'image', "
           "'source': {'type': 'base64', 'media_type': 'image/png', 'data': sys.argv[1]}}]} for n in range(8)]; "
           "json.dump(d, open(p, 'w'))")
    look = shlex.join([sys.executable, "-c", add, PIXEL])
    one = run([[bash(1, look)], [bash(2, look)], [bash(3, "echo on")], [text("Seen.")]], model="claude-opus-5-5")
    assert one.agent.submit("Look at the pictures.") == ("replied", "Seen.")
    assert len(one.requests) == 4
    extends(one.requests)                       # so what one request cached, the next one reads
    blocks = [[b for m in r["messages"] for b in m["content"]] for r in one.requests]
    assert all(len(b) - len(a) < 20 for a, b in zip(blocks, blocks[1:]))         # within the API's reach
    assert "[Image: source" not in json.dumps(one.requests)
    inside = [b for block in blocks[-1] if block["type"] == "tool_result" and isinstance(block["content"], list)
              for b in block["content"] if b["type"] == "image"]
    assert [b["source"]["data"] for b in inside] == [PIXEL] * 16
    nothing_left_behind()


def test_requests_extend_one_another_across_a_stop_a_restart_and_a_compaction(run):
    held, arrived, release = held_reply([text("never read")])

    def summary(request):
        return request["system"][-1]["text"] == compaction.SYSTEM

    def later(body):
        return [text("SUMMARY OF THE WORK" if summary(body) else "Went on.")]

    one = run([[bash(1, "echo one >> log.txt")], [text("First.")], held, [text("Second.")], [text("Third.")],
               TOO_LONG, later, later, later, later, later], compaction={"keep_recent_tokens": 10})
    assert one.agent.submit("One. " + "It has a long description. " * 200) == ("replied", "First.")
    worker, outcome = one.in_background("Two.")
    assert arrived.wait(60)
    one.agent.cancel()
    worker.join(30)
    release.set()
    assert outcome == ["cancelled"]
    assert one.agent.submit("Two, again.") == ("replied", "Second.")
    again = one.reopened()                           # another Freehand process, and so another adapter
    assert again.submit("Three.") == ("replied", "Third.")
    assert again.submit("Four.") == ("replied", "Went on.")
    assert again.submit("Five.") == ("replied", "Went on.")
    sent = one.requests
    check_requests(one)
    # What a prompt cache holds stays readable: across the stop (the stopped request included) and the restart.
    extends(sent[:6])
    # Freehand's own compaction starts the conversation anew from its summary, as it does on every provider; from
    # there each request extends the last again.
    summaries = [number for number, request in enumerate(sent) if summary(request)]
    assert summaries and summaries[0] == 6
    assert all(request["tools"] == [] for request in map(sent.__getitem__, summaries))
    resumed = sent[summaries[-1] + 1:]
    assert len(resumed) == 2 and resumed[0]["messages"][0]["content"][0]["text"].startswith(compaction.PREFIX)
    extends(resumed)
    # Freehand's prompt is the same block throughout. Claude Code's first block (its billing header) holds a short
    # mark that follows the conversation's first message, so it is one value before the summary and another after.
    assert len({json.dumps(unmarked(request["system"])[1:]) for request in sent if not summary(request)}) == 1
    assert len({request["system"][0]["text"] for request in sent[:6]}) == 1
    nothing_left_behind()


def test_a_transcript_from_when_tools_had_a_prefix_goes_on_under_freehands_names(run):
    one = run([[bash(1, "echo one >> log.txt; echo one")], [text("First.")], [bash(2, "echo two >> log.txt")],
               [text("Second.")]])
    assert one.agent.submit("Run it.") == ("replied", "First.")
    # As the earlier version left it: the tool's own name (the transcript never held the prefix), and the prefix
    # inside the identifier the service had made up for the call.
    old_id = f"toolu_{OLD_PREFIX}bash_1"
    path = one.session / "transcript.json"
    path.write_text(path.read_text().replace("toolu_bash_1", old_id))
    again = one.reopened()
    assert again.submit("And again.") == ("replied", "Second.")
    check_requests(one)
    for request in one.requests[2:]:
        assert [tool["name"] for tool in request["tools"]] == ["bash"]
        blocks = [block for message in request["messages"] for block in message["content"]]
        assert [(b["name"], b["id"]) for b in blocks if b["type"] == "tool_use"][0] == ("bash", old_id)
        assert [b["tool_use_id"] for b in blocks if b["type"] == "tool_result"][0] == old_id
    assert one.ran() == ["one", "two"]


@pytest.mark.parametrize("stop", ["pause_turn", "model_context_window_exceeded", "stop_sequence"])
def test_whatever_a_reply_ends_with_claude_code_sends_nothing_after_it(run, stop):
    one = run([([text("So far")], stop), [text("Next.")], [text("Next.")], [text("Next.")]])
    one.agent.submit("Do it.")
    # Whatever follows is Freehand's own doing, by its own rules for that ending.
    check_requests(one)
    assert not any(phrase in json.dumps(one.requests) for phrase in NATIVE_FOLLOW_UPS)
    nothing_left_behind()


def test_a_reply_cut_off_in_the_middle_runs_nothing_and_is_freehands_to_retry(run):
    one = run([("cut", [text("Half an answ"), bash(1, "echo cut >> log.txt")]), [text("Whole.")]],
              stream_max_retries=1)
    assert one.agent.submit("Do it.") == ("replied", "Whole.")
    # The stream ended without its last events. Claude Code made no second request of its own for it (it has a way
    # of asking again without streaming); the one that followed is Freehand's retry.
    assert len(one.requests) == len(one.asked) == 2 and one.ran() == []
    check_requests(one)
    assert "Half an answ" not in json.dumps(transcript(one.session))
    nothing_left_behind()


class Dropping:
    """Takes each connection and closes it without a word, as a network that drops does. Counts them."""

    def __init__(self, script=None, usage=None):
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(64)
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"
        self.connections, self.requests = 0, []
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            self.connections += 1
            connection.close()

    def close(self):
        self.listener.close()


def test_a_dropped_connection_is_tried_again_by_freehand_alone(run):
    one = run([], server=Dropping, stream_max_retries=2, request_max_retries=2, unbounded_connection_retries=False)
    status, _ = one.agent.submit("Do it.")
    assert status == "error" and len(one.asked) >= 2
    # One connection for each of Freehand's attempts: Claude Code, told to retry nothing, tried none again.
    assert one.server.connections == len(one.asked)
    nothing_left_behind()


def test_the_claude_code_version_in_use_is_one_the_checks_were_run_against(run):
    sdk = pytest.importorskip("claude_agent_sdk")
    said = subprocess.run([os.environ["FREEHAND_CLAUDE_CLI"], "--version"], capture_output=True, text=True, timeout=60)
    version = said.stdout.split()[0]
    one = run([[text("Hello.")]])
    assert one.agent.submit("Hi.") == ("replied", "Hello.")
    # An unverified version is said in the log, and its replies are still checked one by one.
    assert (claude_turn.UNTESTED.format(version=version) in one.logged()) is (
        version not in sdk.TESTED_CLAUDE_CODE_VERSIONS)
    assert version in sdk.TESTED_CLAUDE_CODE_VERSIONS, (
        f"Claude Code {version} is not in the SDK's TESTED_CLAUDE_CODE_VERSIONS. Run this file and the SDK's "
        "tests/test_single_inference_runtime.py against it; if both pass, add it there and to docs/claude-agent.md.")


# ---- auth "claude_code" with the official executable -------------------------------------------------------------- #
#
# No test may use a real sign-in, so a wrapper plays a signed-in Claude Code: it answers `auth status` as one would,
# and starts the official executable with a made-up bearer token for the scripted API on this machine. To the runtime
# that is what a sign-in is (a bearer token, and no API key), and everything else is the real thing. What the
# executable says of the account as it starts is rewritten to what a signed-in one says (ACCOUNT, as observed), by a
# child that passes the rest of its output through: the process Freehand starts and stops stays the real executable.

def wrapped_claude(root, url, status=SUBSCRIBER, credential="ANTHROPIC_AUTH_TOKEN", account=ACCOUNT, version=None):
    script = root / "signed-in-claude"
    script.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
STATUS, HERE, REAL, URL, CREDENTIAL, ACCOUNT, VERSION = %r, %r, %r, %r, %r, %r, %r
if sys.argv[1:] == ["--version"]:
    # A question to the executable, not a start of Claude Code: kept apart from the starts.
    with open(os.path.join(HERE, "version-asked.jsonl"), "a") as out:
        out.write(json.dumps(os.getpid()) + "\n")
    if VERSION is None:
        os.execv(REAL, [REAL, "--version"])
    print(VERSION + " (Claude Code)")
    sys.exit(0)
if sys.argv[1:] == ["auth", "status", "--json"]:
    with open(os.path.join(HERE, "status-asked.jsonl"), "a") as out:
        out.write(json.dumps(os.getpid()) + "\n")
    print(json.dumps(STATUS))
    sys.exit(0 if STATUS.get("loggedIn") else 1)
with open(os.path.join(HERE, "runtime-started.jsonl"), "a") as out:
    given = {k: v for k, v in os.environ.items()
             if k.startswith(("ANTHROPIC_", "CLAUDE_", "AWS_", "ENABLE_", "DISABLE_"))}
    out.write(json.dumps({"arguments": sys.argv[1:], "given": given, "pid": os.getpid()}) + "\n")
os.environ.update({"ANTHROPIC_BASE_URL": URL, CREDENTIAL: "made-up-" + CREDENTIAL.lower()})
if ACCOUNT is not None:
    read, write = os.pipe()
    if os.fork() == 0:
        os.close(write)
        out = os.fdopen(1, "wb", buffering=0)
        for line in os.fdopen(read, "rb"):
            try:
                message = json.loads(line)
                if message.get("type") == "control_response" and "account" in message["response"]["response"]:
                    message["response"]["response"]["account"] = ACCOUNT
                    line = (json.dumps(message) + "\n").encode()
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
            out.write(line)
        os._exit(0)
    os.close(read)
    os.dup2(write, 1)
    os.close(write)
os.execv(REAL, [REAL] + sys.argv[1:])
''' % (status, str(root), os.environ["FREEHAND_CLAUDE_CLI"], url, credential, account, version))
    script.chmod(0o755)
    return str(script)


def versioned_claude(root, version):
    """The official executable, except that it says it is another version when asked which it is."""
    script = root / "claude-of-another-version"
    script.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
HERE, REAL, VERSION = %r, %r, %r
with open(os.path.join(HERE, "runtime-started.jsonl" if sys.argv[1:] != ["--version"] else "version-asked.jsonl"),
          "a") as out:
    out.write(json.dumps({"arguments": sys.argv[1:], "pid": os.getpid()}) + "\n")
if sys.argv[1:] == ["--version"]:
    print(VERSION + " (Claude Code)")
    sys.exit(0)
os.execv(REAL, [REAL] + sys.argv[1:])
''' % (str(root), os.environ["FREEHAND_CLAUDE_CLI"], version))
    script.chmod(0o755)
    return str(script)


@pytest.fixture
def signed_in_run(native, tmp_path, monkeypatch):
    sdk = pytest.importorskip("claude_agent_sdk")
    if "session_on_disk" not in __import__("inspect").signature(sdk.single_inference).parameters:
        pytest.skip("Needs the Claude Agent SDK whose single_inference() takes session_on_disk")
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    runs = []

    def start(script, status=SUBSCRIBER, credential="ANTHROPIC_AUTH_TOKEN", account=ACCOUNT, version=None,
              **config):
        one = Run(tmp_path, monkeypatch, script, None, **{"auth": "claude_code", **config})
        # Freehand's own setting is Anthropic's address; only the wrapper knows where the scripted API is.
        one.agent.cfg["api_base"] = None
        config = one.session / "config.json"
        config.write_text(json.dumps({**json.loads(config.read_text()), "api_base": None}))
        monkeypatch.setenv("FREEHAND_CLAUDE_CLI",
                           wrapped_claude(tmp_path, one.server.url, status, credential, account, version))
        runs.append(one)
        return one
    yield start
    for one in runs:
        one.close()


def started(root, log="runtime-started.jsonl"):
    log = root / log
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


UNTESTED_VERSION = "2.1.999"


def test_a_claude_code_of_an_untested_version_is_not_started_until_that_version_is_approved(run, monkeypatch):
    one = run([[bash(1, "echo one >> log.txt; echo one")], [text("Done.")], [text("Never.")]], request_max_retries=3,
              stream_max_retries=3)
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", versioned_claude(one.root, UNTESTED_VERSION))
    outcome, summary = one.agent.submit("Do it.")
    assert outcome == "error" and f"Claude Code {UNTESTED_VERSION} is not a version" in summary
    assert f"{claude_turn.UNTESTED_SWITCH}={UNTESTED_VERSION}:" in summary and RUNTIME in summary
    # Asked which version it is, once, and nothing more: no start, no request, no session, no retry.
    assert len(started(one.root, "version-asked.jsonl")) == 1 and started(one.root) == []
    assert one.requests == [] and one.ran() == []
    nothing_left_behind()
    # An approval of some other version is not an approval of this one.
    monkeypatch.setenv(claude_turn.UNTESTED_SWITCH, "2.1.998")
    outcome, summary = one.agent.submit("Do it.")
    assert outcome == "error" and "nothing was sent" in summary and one.requests == [] and started(one.root) == []
    # The person's word for this very version: the turn runs as any other, every reply checked as before.
    monkeypatch.setenv(claude_turn.UNTESTED_SWITCH, UNTESTED_VERSION)
    assert one.agent.submit("Do it.") == ("replied", "Done.")
    assert len(one.requests) == 2 and one.ran() == ["one"] and len(started(one.root)) == 2
    assert [len(request["messages"]) for request in one.requests] == [1, 3]
    nothing_left_behind()
    # Withdrawn, it is refused again: the approval is read with every call, not remembered.
    monkeypatch.delenv(claude_turn.UNTESTED_SWITCH)
    outcome, summary = one.agent.submit("And again.")
    assert outcome == "error" and "nothing was sent" in summary and len(one.requests) == 2


def test_sign_in_route_asks_no_untested_claude_code_how_it_is_signed_in(signed_in_run, monkeypatch):
    one = signed_in_run([[text("Hello.")], [text("Never.")]], version=UNTESTED_VERSION)
    outcome, summary = one.agent.submit("Say hello.")
    assert outcome == "error" and f"Claude Code {UNTESTED_VERSION} is not a version" in summary
    # Not started for anything: not for its sign-in status, and not for its list of models either.
    assert started(one.root, "status-asked.jsonl") == [] and started(one.root) == [] and one.requests == []
    with pytest.raises(ClaudeTurnError, match="is not a version"):
        claude_turn.models(one.agent.cfg)
    assert started(one.root, "status-asked.jsonl") == [] and started(one.root) == []
    monkeypatch.setenv(claude_turn.UNTESTED_SWITCH, UNTESTED_VERSION)
    assert one.agent.submit("Say hello.") == ("replied", "Hello.")
    assert len(one.requests) == 1 and len(started(one.root, "status-asked.jsonl")) == 1
    assert not list(Path(os.environ["CLAUDE_CONFIG_DIR"]).rglob("*.jsonl")) and record_folder() == []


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
    assert record_folder() == [] and one.agent.meta["auth"] == "claude_code"
    assert key not in "".join(p.read_text(errors="replace") for p in theirs.rglob("*") if p.is_file())
    # Asked for the plan's usage beside each request, a Claude Code that has no plan reports none; none is made up.
    assert via(one.agent).plan == {}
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


@pytest.mark.parametrize("account,says,most", [
    (None, "would sign this request with 'ANTHROPIC_API_KEY', not with its sign-in; it was stopped", 1),
    (ACCOUNT, "not with its sign-in; the reply was discarded", 1)])
def test_sign_in_route_discards_what_an_api_key_signed(signed_in_run, account, says, most):
    # A Claude Code that says it is signed in and then signs with a key (a setting changed in between, say). What it
    # says of the credential as it starts stops it at once; one that said nothing of it there is caught by the reply.
    one = signed_in_run([[text("billed to a key")], [text("never")]], credential="ANTHROPIC_API_KEY",
                        account=account, request_max_retries=3, stream_max_retries=3)
    outcome, summary = one.agent.submit("Do it.")
    assert outcome == "error" and says in summary and "example.invalid" not in summary
    assert "billed to a key" not in json.dumps(transcript(one.session))
    # Not tried again. The start-up message comes as the request goes out, so one may have been sent by then.
    assert len(one.requests) <= most and len(one.asked) == 1
    assert not list(Path(os.environ["CLAUDE_CONFIG_DIR"]).rglob("*.jsonl")) and record_folder() == []


def test_sign_in_route_keeps_freehands_rules_for_failures_and_cut_off_replies(signed_in_run):
    one = signed_in_run([OVERLOADED, ([text("Partial")], "max_tokens"), [text("Whole.")]], request_max_retries=1)
    outcome, _ = one.agent.submit("Do it.")
    assert outcome == "replied" and len(one.requests) == len(one.asked) == 3
    assert not any(phrase in json.dumps(one.requests) for phrase in NATIVE_FOLLOW_UPS)
    assert not list(Path(os.environ["CLAUDE_CONFIG_DIR"]).rglob("*.jsonl"))


def test_sign_in_route_stopping_a_reply_leaves_their_directory_as_it_was(signed_in_run):
    theirs = Path(os.environ["CLAUDE_CONFIG_DIR"])
    mine = theirs / "projects" / "-their-project" / "0b0b0b0b-1111-4222-8333-444444444444.jsonl"
    mine.parent.mkdir(parents=True)
    mine.write_text(json.dumps({"type": "user", "message": {"role": "user", "content": "my own work"}}) + "\n")
    held, arrived, release = held_reply([tool_use("bash", 1, command="echo late >> log.txt")])
    one = signed_in_run([held, [text("After the stop.")]])
    worker, outcome = one.in_background("Do it.")
    assert arrived.wait(60)
    runtime, adapter_process = one.runtime(), one.bridge.process
    # For the length of the call the conversation is a file in their directory; Freehand's record of it is not.
    ours, = [path for path in session_files(theirs) if path != mine]
    assert len(records()) == 1 and str(theirs) not in str(records()[0])
    one.agent.cancel()
    worker.join(30)
    release.set()
    assert outcome == ["cancelled"] and one.bridge.last_stop == "asked" and not alive(runtime)
    assert one.bridge.process is adapter_process and adapter_process.poll() is None
    assert session_files(theirs) == [mine] and record_folder() == [] and not ours.exists()
    assert mine.read_text().count("my own work") == 1 and one.ran() == []
    assert one.agent.submit("Hello again.") == ("replied", "After the stop.")
    # The adapter stayed, and with it what Claude Code had said once about its surroundings: it is where it was.
    first, second = (runtime_notes(request["messages"])[0] for request in one.requests)
    assert list(first) == [1] and second == first
    assert session_files(theirs) == [mine]


@pytest.mark.parametrize("continued", [False, True])
def test_sign_in_route_removes_its_own_orphaned_file_and_never_one_of_theirs(signed_in_run, monkeypatch, continued):
    theirs = Path(os.environ["CLAUDE_CONFIG_DIR"])
    held, arrived, release = held_reply([text("never read")])
    one = signed_in_run([held, [text("Back again.")]], stream_max_retries=0)
    worker, outcome = one.in_background("Do it.")
    assert arrived.wait(60)
    left, = session_files(theirs)
    # Sessions of the person's own: one beside Freehand's file, in the same project, and one elsewhere.
    row = json.dumps({"type": "user", "message": {"role": "user", "content": "my own work"}}) + "\n"
    beside = left.with_name("0a0a0a0a-1111-4222-8333-444444444444.jsonl")
    elsewhere = theirs / "projects" / "-their-project" / "0b0b0b0b-1111-4222-8333-444444444444.jsonl"
    elsewhere.parent.mkdir(parents=True)
    for mine in (beside, elsewhere):
        mine.write_text(row)
    with monkeypatch.context() as killed:
        # As when Freehand is killed with everything it started: no code of its own runs afterwards.
        killed.setattr(Bridge, "sweep", lambda self: [])
        os.killpg(one.bridge.process.pid, signal.SIGKILL)
        worker.join(60)
    release.set()
    assert outcome and outcome[0][0] == "error" and left.exists() and len(records()) == 1
    written = left.read_bytes()
    if continued:
        # The person found it in Claude Code and went on with it: from then on it is theirs.
        with left.open("a") as out:
            out.write(json.dumps({"type": "user", "message": {"role": "user", "content": "and then?"}}) + "\n")
    again = one.reopened()
    assert again.submit("Still there?") == ("replied", "Back again.")
    assert left.exists() is continued and record_folder() == []
    assert session_files(theirs) == sorted([beside, elsewhere] + ([left] if continued else []))
    assert beside.read_text() == row and elsewhere.read_text() == row
    assert (claude_turn.SWEPT.format(count=1) in one.logged()) is not continued
    assert (claude_turn.KEPT.format(count=1) in one.logged()) is continued
    if continued:
        assert left.read_bytes().startswith(written) and b"and then?" in left.read_bytes()


def test_sign_in_route_lists_the_models_claude_code_names_without_a_model_request(signed_in_run):
    one = signed_in_run([[text("never")]])
    listed = claude_turn.models(one.agent.cfg)
    assert one.requests == [] and listed["runtime_version"]
    names = [model["id"] for model in listed["models"]]
    # Whatever Claude Code named, and nothing Freehand added: no list of its own is mixed in.
    assert names and len(set(names)) == len(names) and all(isinstance(name, str) and name for name in names)
    assert set(listed["models"][0]) == {"id", "efforts", "adaptive_thinking", "thinking_off"}
    assert not list(Path(os.environ["CLAUDE_CONFIG_DIR"]).rglob("*.jsonl")) and record_folder() == []
    # Claude Code was asked how it is signed in first, and was started with no key and no address.
    run, = started(one.root)
    assert not [name for name in run["given"] if "KEY" in name or "AUTH" in name or "BASE_URL" in name]


def test_sign_in_route_what_claude_code_says_once_is_said_anew_after_a_restart(signed_in_run):
    one = signed_in_run([[text("First.")], [text("Second.")], [text("Third.")], [text("Fourth.")]])
    assert one.agent.submit("One.") == ("replied", "First.")
    assert one.agent.submit("Two.") == ("replied", "Second.")
    again = one.reopened()                           # a new adapter, which remembers nothing of the old one's
    assert again.submit("Three.") == ("replied", "Third.")
    assert again.submit("Four.") == ("replied", "Fourth.")
    notes = [runtime_notes(request["messages"])[0] for request in one.requests]
    # Before the restart it sits after the first message. The new adapter cannot give it back (it holds the account's
    # address, so Freehand keeps it in memory only), and Claude Code says it again where the conversation then ends:
    # the requests after a restart share the old ones' beginning up to the first message and no further, once.
    assert [list(found) for found in notes[:2]] == [[1], [1]] and notes[0] == notes[1]
    (moved,), (kept,) = (list(found) for found in notes[2:])
    assert moved == kept and moved > 1 and notes[2] == notes[3]
    # Whatever it says and wherever, the conversation beside it is Freehand's, whole and unchanged.
    for request, body in zip(one.requests, one.asked):
        assert conversation(runtime_notes(request["messages"])[1]) == conversation(body["messages"])
    assert not list(Path(os.environ["CLAUDE_CONFIG_DIR"]).rglob("*.jsonl")) and record_folder() == []


# ---- the ACP server (`freehand acp`) on this provider, through its real stdio entry point ------------------------ #

def acp_settings(server, **more):
    """The person's settings, as `freehand acp` reads them: ACP itself chooses neither provider nor credential."""
    sessions.write_settings({"api_base": server.url, "provider": "claude-agent", "api_key_env": "ACP_TEST_KEY",
                             "model": "claude-sonnet-5-5", "session_titles": "off", "request_max_retries": 0,
                             "stream_max_retries": 0, **more})


@pytest.fixture
def acp(native, tmp_path):
    """ACP clients of this test, each a `freehand acp` process of its own, and the folder they work in."""
    work = tmp_path / "project"
    work.mkdir()
    Path(os.environ["CLAUDE_CONFIG_DIR"]).mkdir(exist_ok=True)       # the person's own Claude Code directory
    made = []

    def connect():
        made.append(Peer())
        return made[-1]
    yield SimpleNamespace(connect=connect, work=work)
    for peer in made:
        if peer.proc.poll() is None:
            peer.close()


def answered(peer, request, within=120):
    return peer.until(lambda message: message.get("id") == request, within)


def chunks(peer):
    return "".join(update["content"]["text"] for update in updates(peer, "agent_message_chunk"))


def sent(request):
    """A request's conversation as Freehand sent it: without what Claude Code itself writes into one."""
    return runtime_notes(request["messages"])[1]


def in_flight():
    """The adapter and the Claude Code of the call that is running, by Freehand's own record of it."""
    record, = records()
    return json.loads(record.read_text())["pid"], json.loads(record.with_suffix(".runtime").read_text())["pid"]


def test_acp_runs_a_turn_through_claude_code_and_freehand_runs_the_tool(acp):
    server = FakeAnthropic([[text("Checking."), bash(1, "printf acp-demo > result.txt; printf ran")],
                            [text("Done ✓")], [text("Resumed.")]])
    acp_settings(server)
    try:
        peer = acp.connect()
        # Nothing to sign in to through ACP: the credential is the person's own setting, and ACP offers none.
        assert peer.initialize()["authMethods"] == []
        sid = peer.new(acp.work)
        assert answered(peer, peer.prompt(sid, "write a file"))["result"] == {"stopReason": "end_turn"}
        # The reply was streamed as it came, and the command was Freehand's to run, in the client's folder.
        assert "Checking." in chunks(peer) and "Done ✓" in chunks(peer)
        assert (acp.work / "result.txt").read_text() == "acp-demo"
        call, = updates(peer, "tool_call")
        assert call["kind"] == "execute" and call["rawInput"]["command"].startswith("printf acp-demo")
        done = updates(peer, "tool_call_update")[-1]
        assert done["toolCallId"] == call["toolCallId"] and done["status"] == "completed"
        assert "ran" in done["content"][0]["content"]["text"]
        # Two calls, one request each, with Freehand's prompt, its one tool, and the result it produced itself.
        first, second = server.requests
        for request in server.requests:
            assert [tool["name"] for tool in request["tools"]] == ["bash"]
            assert request["system"][-1]["text"].startswith("You are a coding agent.")
            assert request["model"] == "claude-sonnet-5-5"
        result, = [block for block in sent(second)[-1]["content"] if block["type"] == "tool_result"]
        assert "ran" in json.dumps(result["content"]) and len(sent(first)) == 1
        nothing_left_behind()
        peer.close()
        # Another ACP process loads the session and goes on from Freehand's transcript: nothing of Claude Code's.
        resumed = acp.connect()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(acp.work), "mcpServers": []})
        assert updates(resumed, "user_message_chunk") and updates(resumed, "tool_call")
        assert answered(resumed, resumed.prompt(sid, "continue"))["result"] == {"stopReason": "end_turn"}
        assert "Resumed." in chunks(resumed)
        assert [len(sent(request)) for request in server.requests] == [1, 3, 5]
        assert set(server.paths) <= {"/v1/messages?beta=true"}
        nothing_left_behind()
    finally:
        server.close()


def test_acp_cancel_stops_claude_code_and_the_session_goes_on(acp):
    held, arrived, release = held_reply([bash(1, "echo late >> log.txt")])
    server = FakeAnthropic([held, [text("After the stop.")]])
    acp_settings(server)
    try:
        peer = acp.connect()
        peer.initialize()
        sid = peer.new(acp.work)
        waiting = peer.prompt(sid, "Do it.")
        assert arrived.wait(60)
        adapter_process, runtime = in_flight()
        assert alive(runtime) and len(session_files(own_directory())) == 1
        began = time.monotonic()
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert answered(peer, waiting)["result"] == {"stopReason": "cancelled"}
        took = time.monotonic() - began
        release.set()
        # Asked to leave, not killed after a wait: Claude Code is gone, the adapter is still there, nothing is left.
        assert took < 5 and not alive(runtime) and alive(adapter_process)
        nothing_left_behind()
        assert not (acp.work / "log.txt").exists() and not updates(peer, "tool_call")
        assert answered(peer, peer.prompt(sid, "Hello again."))["result"] == {"stopReason": "end_turn"}
        assert "After the stop." in chunks(peer) and alive(adapter_process)
        # The reply that was stopped is in no later request: the conversation is the two prompts.
        assert len(server.requests) == 2 and "echo late" not in json.dumps(server.requests[1]["messages"])
        assert {message["role"] for message in sent(server.requests[1])} == {"user"}
        peer.close()
        assert gone(adapter_process, 15)
        nothing_left_behind()
    finally:
        release.set()
        server.close()


def test_an_acp_client_that_goes_away_during_a_reply_leaves_no_claude_code(acp):
    held, arrived, release = held_reply([text("never read")])
    server = FakeAnthropic([held])
    acp_settings(server)
    try:
        peer = acp.connect()
        peer.initialize()
        peer.prompt(peer.new(acp.work), "Do it.")
        assert arrived.wait(60)
        adapter_process, runtime = in_flight()
        assert alive(runtime)
        peer.close()                                 # its input ends; it leaves by itself, with status 0
        release.set()
        assert gone(runtime, 15) and gone(adapter_process, 15)
        nothing_left_behind()
        assert len(server.requests) == 1
    finally:
        release.set()
        server.close()


def test_acp_sends_nothing_through_an_untested_claude_code_without_the_persons_approval(acp, tmp_path, monkeypatch):
    server = FakeAnthropic([[text("Approved.")]])
    acp_settings(server)
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", versioned_claude(tmp_path, UNTESTED_VERSION))
    try:
        peer = acp.connect()
        peer.initialize()
        sid = peer.new(acp.work)
        failed = answered(peer, peer.prompt(sid, "Say it."))
        assert failed["error"]["code"] == -32603 and server.requests == [] and started(tmp_path) == []
        # The protocol's error says nothing of the cause; the session's own log does, for the person.
        log = (sessions.sessions_dir() / sid / "log" / "harness.log").read_text()
        assert f"Claude Code {UNTESTED_VERSION} is not a version" in log and claude_turn.UNTESTED_SWITCH in log
        peer.close()
        nothing_left_behind()
        monkeypatch.setenv(claude_turn.UNTESTED_SWITCH, UNTESTED_VERSION)
        approved = acp.connect()
        approved.initialize()
        approved.request("session/load", {"sessionId": sid, "cwd": str(acp.work), "mcpServers": []})
        assert answered(approved, approved.prompt(sid, "Say it."))["result"] == {"stopReason": "end_turn"}
        assert "Approved." in chunks(approved) and len(server.requests) == 1
    finally:
        server.close()


def test_acp_uses_the_sign_in_route_only_with_the_persons_switch(acp, tmp_path, monkeypatch):
    sdk = pytest.importorskip("claude_agent_sdk")
    if "session_on_disk" not in __import__("inspect").signature(sdk.single_inference).parameters:
        pytest.skip("Needs the Claude Agent SDK whose single_inference() takes session_on_disk")
    server = FakeAnthropic([[text("Hello from the plan.")]])
    # The person's own settings name the sign-in; ACP has no argument and no method that would.
    sessions.write_settings({"provider": "claude-agent", "auth": "claude_code", "model": "claude-sonnet-5-5",
                             "session_titles": "off", "request_max_retries": 0, "stream_max_retries": 0})
    monkeypatch.setenv("FREEHAND_CLAUDE_CLI", wrapped_claude(tmp_path, server.url))
    monkeypatch.delenv(claude_turn.SIGN_IN_SWITCH, raising=False)
    theirs = Path(os.environ["CLAUDE_CONFIG_DIR"])
    try:
        peer = acp.connect()
        assert peer.initialize()["authMethods"] == []
        sid = peer.new(acp.work)
        refused = answered(peer, peer.prompt(sid, "Say hello."))
        # Off: refused before a turn starts. Claude Code was not asked anything, and nothing went anywhere.
        assert refused["error"]["code"] == -32000 and server.requests == []
        for asked in ("runtime-started.jsonl", "status-asked.jsonl", "version-asked.jsonl"):
            assert started(tmp_path, asked) == []
        assert not updates(peer, "agent_message_chunk")
        peer.close()
        # With the person's switch in the environment `freehand acp` is started in, the same session runs.
        monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
        signed = acp.connect()
        signed.initialize()
        signed.request("session/load", {"sessionId": sid, "cwd": str(acp.work), "mcpServers": []})
        assert answered(signed, signed.prompt(sid, "Say hello."))["result"] == {"stopReason": "end_turn"}
        assert "Hello from the plan." in chunks(signed) and len(server.requests) == 1
        # No key and no address were given to Claude Code, and its directory holds no session of Freehand's.
        run, = started(tmp_path)
        assert not [name for name in run["given"] if name.startswith("ANTHROPIC_")]
        assert session_files(theirs) == [] and record_folder() == []
        assert "example.invalid" not in json.dumps(signed.seen)
    finally:
        server.close()


def test_each_reply_keeps_how_full_the_claude_plan_was():
    """2026-12-21 (Sanket: "I don't want only how much dollar it consume"): with each reply on Claude Code's own sign-in,
    how full the plan's windows were, so a session shows how much of the plan it used; nothing on the key route"""
    plan = adapter.plan_of(None, REPORT)
    snap = claude_turn.plan_snapshot(plan)
    assert snap == {"windows": {"five_hour": {"used": 48, "resets": "2026-12-19T18:00:00Z"}, "seven_day": {"used": 19.5}},
                    "models": [{"name": "Fable", "used": 40.2, "resets": "2026-12-21T09:00:00.000000+00:00"},
                               {"name": "Opus 5.5", "used": 7.5}], "extra_usage": False}
    assert claude_turn.plan_snapshot({}) is None and claude_turn.plan_snapshot(None) is None
    assert claude_turn.plan_snapshot({"status": "allowed"}) is None          # a limit state alone says nothing of how full
