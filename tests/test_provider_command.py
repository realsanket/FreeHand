"""/provider in the terminal: a session moved to another of the person's connections, then to one of its models."""
from __future__ import annotations

import json

import pytest

from fake_providers import FakeChat
from fakes import FakeResponses, say
from repl_driver import Driver, wait_until
from freehand import connections, session, ui
from freehand.runtime import auth, claude_turn

DOWN, UP, ESC = "\x1b[B", "\x1b[A", "\x1b"
SIGN_IN = {"provider": "claude-agent", "auth": "claude_code"}


def saved(first: str, second: str, **more) -> dict:
    """Two connections that need no key: the active one speaks the Responses API, the other Chat Completions."""
    one = {"provider": "openai-responses", "api_base": first, "auth": "none", "model": "gpt-test"}
    two = {"provider": "openai-chat", "api_base": second, "auth": "none", "model": "chat-a", "request_extra": {"x": 1}}
    return {**one, "active_connection": "one",
            "connections": {"one": {"name": "First", "config": one},
                            "two": {"name": "Second", "config": two, "models": ["chat-a", "chat-b"]}, **more}}


class Screen:
    """The terminal, with the rows of each picker it showed."""

    def __init__(self, tmp_path):
        self.drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
        self.app, self.pickers = self.drv.app, []
        ask = self.app.select

        def select(title, rows, **more):
            self.pickers.append((title, list(rows)))
            return ask(title, rows, **more)
        self.app.select = select

    def asked(self, title):
        wait_until(lambda: self.app.asking == title, what=f"the {title} picker")
        return self.pickers[-1][1]

    def settled(self):
        wait_until(lambda: self.app.asking is None and self.app.prompt.app.is_running, what="the prompt")

    def close(self):
        if self.app.asking:
            self.drv.send(ESC)
            self.settled()
        self.drv.quit()


@pytest.fixture
def servers():
    made = [FakeResponses([[say("First reply.")]]), FakeChat([{"content": "Second reply."}])]
    yield made
    for srv in made:
        srv.close()


@pytest.fixture
def screen(tmp_path, servers):
    session.write_settings(saved(servers[0].url, servers[1].url))
    made = Screen(tmp_path)
    yield made
    made.close()


def session_config(app) -> dict:
    return json.loads((app.dir / "config.json").read_text(encoding="utf-8"))


def test_a_session_moves_to_another_connection_and_one_of_its_models(screen, servers):
    responses, chat = servers
    before = session.read_settings()
    screen.drv.turn("hello")
    screen.drv.send("/provider\r")
    assert screen.asked("Provider") == [("First", "current"), ("Second", "")]
    screen.drv.send(DOWN + "\r")
    assert screen.asked("Model · Second") == [("chat-a", ""), ("chat-b", "")]      # its saved list, its model first
    screen.drv.send(DOWN + "\r")
    screen.settled()
    cfg = screen.app.agent.cfg
    assert screen.app.agent.provider.name == "openai-chat"
    assert (cfg["provider"], cfg["api_base"], cfg["model"], cfg["auth"]) == ("openai-chat", chat.url, "chat-b", "none")
    assert cfg["request_extra"] == {"x": 1} and cfg["connection_id"] == "two"
    kept = session_config(screen.app)
    assert all(kept[key] == cfg[key] for key in ("provider", "api_base", "model", "request_extra", "connection_id"))
    assert session.read_settings() == before                    # new sessions of a later run start as they did
    assert "Switched to the Chat Completions API" in screen.drv.out
    assert "Provider: Second · model: chat-b" in screen.drv.out

    screen.drv.turn("again")
    sent = chat.requests[0]
    assert sent["model"] == "chat-b" and sent["x"] == 1
    texts = json.dumps(sent["messages"])
    assert "hello" in texts and "First reply." in texts          # the conversation went along
    assert "was converted to the Chat Completions API format" in texts
    assert len(responses.requests) == 1 and "Second reply." in screen.drv.out


def test_new_sessions_of_this_run_stay_with_the_pick(screen, servers):
    screen.drv.send("/provider\r")
    screen.asked("Provider")
    screen.drv.send(DOWN + "\r")
    screen.asked("Model · Second")
    screen.drv.send("\r")
    screen.settled()
    first = screen.app.dir
    screen.drv.send("/new\r")
    wait_until(lambda: screen.app.dir != first, what="the new session")
    cfg = session_config(screen.app)
    assert (cfg["provider"], cfg["api_base"], cfg["model"]) == ("openai-chat", servers[1].url, "chat-a")
    assert cfg["request_extra"] == {"x": 1}
    assert session.read_settings()["provider"] == "openai-responses"


def test_the_provider_a_session_has_opens_the_model_picker(screen, monkeypatch):
    monkeypatch.setattr(ui, "_fetch_models", lambda cfg: ["gpt-test", "gpt-other"])
    screen.drv.send("/provider\r")
    screen.asked("Provider")
    screen.drv.send("\r")
    assert screen.asked("Model") == [("gpt-test", "current"), ("gpt-other", "")]
    screen.drv.send(DOWN + "\r")
    screen.settled()
    assert screen.app.agent.cfg["model"] == "gpt-other" and screen.app.agent.provider.name == "openai-responses"
    assert session.read_settings()["model"] == "gpt-other"       # /model's own rule: the model of new sessions


def test_leaving_either_picker_changes_nothing(screen):
    before = dict(screen.app.agent.cfg)
    screen.drv.send("/provider\r")
    screen.asked("Provider")
    screen.drv.send(ESC)
    screen.settled()
    screen.drv.send("/provider\r")
    screen.asked("Provider")
    screen.drv.send(DOWN + "\r")
    screen.asked("Model · Second")
    screen.drv.send(ESC)
    screen.settled()
    assert screen.app.agent.cfg == before and screen.app.agent.provider.name == "openai-responses"
    assert "Provider:" not in screen.drv.out


def test_a_model_the_list_does_not_have_can_be_typed(screen, servers):
    screen.drv.send("/provider\r")
    screen.asked("Provider")
    screen.drv.send(DOWN + "\r")
    screen.asked("Model · Second")
    screen.drv.send("chat-zz\r")                                 # no row is it: the typed name is the one offered
    screen.settled()
    assert screen.app.agent.cfg["model"] == "chat-zz" and screen.app.agent.cfg["api_base"] == servers[1].url
    assert "Provider: Second · model: chat-zz" in screen.drv.out


def test_a_connection_without_its_key_is_marked_and_not_moved_to(tmp_path, servers, monkeypatch):
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    keyed = {"provider": "openai-chat", "api_base": "http://127.0.0.1:9/v1", "api_key_env": "NO_SUCH_KEY"}
    session.write_settings(saved(servers[0].url, servers[1].url, three={"name": "Keyed", "config": keyed}))
    screen = Screen(tmp_path)
    try:
        before = dict(screen.app.agent.cfg)
        screen.drv.send("/provider\r")
        assert screen.asked("Provider")[2] == ("Keyed", "not set up: /login")
        screen.drv.send(DOWN + DOWN + "\r")
        screen.settled()
        assert "Keyed is not set up: /login signs in or saves its key." in screen.drv.out
        assert screen.app.agent.cfg == before and len(screen.pickers) == 1
    finally:
        screen.close()


def test_a_list_that_cannot_be_fetched_is_said_and_nothing_moves(tmp_path, servers, monkeypatch):
    settings = saved(servers[0].url, servers[1].url)
    del settings["connections"]["two"]["models"]
    session.write_settings(settings)

    def refused(cfg):
        raise OSError("connection refused")
    monkeypatch.setattr(ui, "_fetch_models", refused)
    screen = Screen(tmp_path)
    try:
        before = dict(screen.app.agent.cfg)
        screen.drv.send("/provider\r")
        screen.asked("Provider")
        screen.drv.send(DOWN + "\r")
        screen.settled()
        assert screen.app.agent.cfg == before and len(screen.pickers) == 1
        assert connections.discovery_error(OSError("connection refused"))[1] in screen.drv.out
    finally:
        screen.close()


def test_the_same_api_at_another_address_converts_nothing_and_leaves_nothing_behind(tmp_path):
    # Another connection that speaks the same API: nothing in the transcript changes, so the model is told nothing,
    # and what only the connection it left had set (extra request fields) does not go to the new one.
    one = FakeChat([{"content": "From the first."}])
    two = FakeChat([{"content": "From the second."}])
    first = {"provider": "openai-chat", "api_base": one.url, "auth": "none", "model": "a", "request_extra": {"x": 1}}
    second = {"provider": "openai-chat", "api_base": two.url, "auth": "none", "model": "b"}
    session.write_settings({**first, "active_connection": "one",
                            "connections": {"one": {"name": "First", "config": first},
                                            "two": {"name": "Second", "config": second, "models": ["b"]}}})
    screen = Screen(tmp_path)
    try:
        screen.drv.turn("hello")
        assert one.requests[0]["x"] == 1
        screen.drv.send("/provider\r")
        screen.asked("Provider")
        screen.drv.send(DOWN + "\r")
        screen.asked("Model · Second")
        screen.drv.send("\r")
        screen.settled()
        cfg = screen.app.agent.cfg
        assert (cfg["api_base"], cfg["model"], cfg["request_extra"]) == (two.url, "b", None)
        assert "Switched to the" not in screen.drv.out and "Provider: Second · model: b" in screen.drv.out
        screen.drv.turn("again")
        sent = two.requests[0]
        texts = json.dumps(sent["messages"])
        assert "x" not in sent and sent["model"] == "b"
        assert "From the first." in texts and "the person switched the model" not in texts
        assert len(one.requests) == 1
    finally:
        screen.close()
        one.close()
        two.close()


def test_a_gateway_connection_takes_the_api_of_the_model_picked_and_is_then_the_current_one(tmp_path, servers,
                                                                                            monkeypatch):
    # The connection's own model is a GPT one; the Claude one picked goes to the Messages API at the gateway.
    monkeypatch.setenv("GW_KEY", "not-a-real-key")
    gateway = {"api_base": "http://127.0.0.1:9/v1", "api_key_env": "GW_KEY"}
    team = {"name": "Team", "config": {"gateway": gateway, "model": "gpt-x"}, "models": ["gpt-x", "claude-y"]}
    session.write_settings(saved(servers[0].url, servers[1].url, gw=team))
    screen = Screen(tmp_path)
    try:
        screen.drv.send("/provider\r")
        assert screen.asked("Provider") == [("First", "current"), ("Second", ""), ("Team", "")]
        screen.drv.send(DOWN + DOWN + "\r")
        assert screen.asked("Model · Team") == [("gpt-x", ""), ("claude-y", "")]
        screen.drv.send(DOWN + "\r")
        screen.settled()
        cfg = screen.app.agent.cfg
        assert screen.app.agent.provider.name == "anthropic"
        assert (cfg["api_base"], cfg["api_key_env"], cfg["auth"]) == ("http://127.0.0.1:9", "GW_KEY", "api_key")
        assert cfg["gateway"] == gateway and cfg["connection_id"] == "gw" and cfg["model"] == "claude-y"
        screen.drv.send("/provider\r")
        assert screen.asked("Provider") == [("First", ""), ("Second", ""), ("Team", "current")]
        screen.drv.send(ESC)
        screen.settled()
    finally:
        screen.close()


# ---- the sign-ins no saved connection reaches ---------------------------------------------------------------------- #
@pytest.mark.parametrize("value", [None, "", "0", "true", "yes"])
def test_claude_codes_sign_in_is_not_offered_unless_the_person_turned_it_on(servers, monkeypatch, value):
    session.write_settings(saved(servers[0].url, servers[1].url))
    monkeypatch.delenv(claude_turn.SIGN_IN_SWITCH, raising=False)
    if value is not None:
        monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, value)
    assert [item["name"] for item in connections.choices()] == ["First", "Second"]


def test_with_the_switch_claude_codes_sign_in_is_offered_and_never_saved(servers, monkeypatch):
    session.write_settings(saved(servers[0].url, servers[1].url))
    path = auth.home() / "config.json"
    before = path.read_bytes()
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    found = connections.choices()
    assert [(item["id"], item["config"], item["ready"]) for item in found[2:]] == [(None, SIGN_IN, True)]
    assert path.read_bytes() == before                           # listing writes nothing


def test_the_other_sign_ins_are_offered_once_they_are_ready(servers, monkeypatch):
    from freehand.runtime import copilot
    settings = saved(servers[0].url, servers[1].url)
    session.write_settings(settings)
    monkeypatch.delenv(claude_turn.SIGN_IN_SWITCH, raising=False)
    assert len(connections.choices()) == 2                       # neither ChatGPT nor Copilot is signed in here
    monkeypatch.setattr(copilot, "ready", lambda: True)
    monkeypatch.setattr(auth.Store, "has_login", lambda self: True)
    offered = [(item["name"], item["id"], item["config"]["provider"]) for item in connections.choices()[2:]]
    assert offered == [(connections.label({"provider": "openai-responses"}), None, "openai-responses"),
                       ("GitHub Copilot", None, "copilot")]
    # one that a saved connection already reaches is not listed twice
    settings["connections"]["cp"] = {"name": "My Copilot", "config": {"provider": "copilot", "auth": "auto"}}
    session.write_settings(settings)
    names = [item["name"] for item in connections.choices() if item["config"]["provider"] == "copilot"]
    assert names == ["My Copilot"]


def test_a_session_moved_to_claude_codes_sign_in_keeps_it_out_of_the_settings(screen, monkeypatch):
    asked = []

    def listed(cfg):
        asked.append((cfg["provider"], cfg["auth"], cfg["connection_id"]))
        return ["claude-haiku-5-5", "claude-opus-5-5"]
    monkeypatch.setattr(ui, "_fetch_models", listed)
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    path = auth.home() / "config.json"
    before = path.read_bytes()
    screen.drv.send("/provider\r")
    assert screen.asked("Provider") == [("First", "current"), ("Second", ""), (ui.CLAUDE_CODE_SIGN_IN, "")]
    screen.drv.send(DOWN + DOWN + "\r")
    rows = screen.asked(f"Model · {ui.CLAUDE_CODE_SIGN_IN}")
    assert rows == [("claude-haiku-5-5", ""), ("claude-opus-5-5", "")] and asked == [("claude-agent", "claude_code",
                                                                                      None)]
    screen.drv.send(UP + "\r")                                   # it starts on the provider's own model, the second
    screen.settled()
    cfg = screen.app.agent.cfg
    assert screen.app.agent.provider.name == "claude-agent"
    assert (cfg["provider"], cfg["auth"], cfg["model"], cfg["connection_id"]) == ("claude-agent", "claude_code",
                                                                                  "claude-haiku-5-5", None)
    assert cfg["api_key_env"] is None or "ANTHROPIC" in cfg["api_key_env"]
    assert session_config(screen.app)["auth"] == "claude_code"   # the session's own file; the route checks the switch
    assert path.read_bytes() == before and b"claude" not in before
    assert f"Provider: {ui.CLAUDE_CODE_SIGN_IN} · model: claude-haiku-5-5" in screen.drv.out
    # a model picked from here on is this session's, and still not the settings'
    screen.drv.send("/model claude-opus-5-5\r")
    wait_until(lambda: screen.app.agent.cfg["model"] == "claude-opus-5-5", what="the model")
    screen.settled()
    assert path.read_bytes() == before
