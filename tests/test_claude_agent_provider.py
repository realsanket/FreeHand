"""The claude-agent provider across Freehand's surfaces: the command line, the terminal and web interfaces, sessions,
connections and exports (docs/claude-agent.md). Nothing here starts Claude Code; tests/test_claude_turn.py does.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import time

import pytest

from fake_providers import text, thinking, tool_use
from fakes import make_session
from freehand import cli, connections, export, session as sessions, ui, workbench
from freehand.runtime import claude_turn, compaction, imagefiles, providers
from freehand.runtime.agent import Agent
from freehand.server import Hub

KEY_ROUTE = {"provider": "claude-agent"}
SIGN_IN = {"provider": "claude-agent", "auth": "claude_code"}
MODELS = {"runtime_version": "2.1.353", "models": [
    {"id": "claude-opus-5-5", "efforts": ["low", "high"], "adaptive_thinking": True, "thinking_off": False},
    {"id": "claude-haiku-5-5", "efforts": [], "adaptive_thinking": True, "thinking_off": False}]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("ANTHROPIC_", "CLAUDE_", "FREEHAND_", "OPENAI_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "freehand-home"))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "freehand-home").mkdir()
    return tmp_path / "freehand-home"


@pytest.fixture
def key(home, monkeypatch):
    value = "sk-ant-test-" + secrets.token_hex(24)
    monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    return value


def settings(home, **values):
    (home / "config.json").write_text(json.dumps(values))


def agent_of(tmp_path, **config):
    agent = Agent(make_session(tmp_path, "https://api.anthropic.com", api_key_env="ANTHROPIC_API_KEY",
                               model="claude-sonnet-5-5", **config))
    agent.start()
    return agent


def listing(monkeypatch, outcome=MODELS):
    """Stand in for the adapter's answer to "which models": what was asked, and nothing started."""
    asked = []

    def models(cfg, timeout=60):
        asked.append(dict(cfg))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(claude_turn, "models", models)
    return asked


# ---- one name for the provider, one format for its transcript ----------------------------------------------------- #

def test_every_place_that_reads_a_transcript_by_provider_knows_the_format(home, key, tmp_path):
    agent = agent_of(tmp_path, **KEY_ROUTE)
    assert agent.provider.name == "claude-agent" and providers.format_of("claude-agent") == "anthropic"
    assert providers.format_of("copilot") == "openai-chat" and providers.format_of("anthropic") == "anthropic"
    items = [{"role": "user", "content": [{"type": "text", "text": "Run it."}]},
             {"role": "assistant", "content": [thinking("plan", "c2ln"), text("Running."),
                                               tool_use("bash", 1, command="echo hi")]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_bash_1", "content": "hi"}]}]
    # What a person had read of a stopped reply, a command's output, a summary's input: as for the anthropic provider.
    assert ui.said_item("claude-agent", "half") == ui.said_item("anthropic", "half") == {
        "role": "assistant", "content": [{"type": "text", "text": "half"}]}
    assert cli._tool_outputs(items, "claude-agent") == cli._tool_outputs(items, "anthropic") == ["hi"]
    direct = agent_of(tmp_path / "direct", provider="anthropic")
    assert compaction.serialize(items, agent.provider) == compaction.serialize(items, direct.provider)
    assert "echo hi" in compaction.serialize(items, agent.provider)
    # An image the person attached is the Messages API's image block in both.
    attached = [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "dot.png"}}]}]
    for one in (agent, direct):
        (Path(one.cfg["workdir"]) / "dot.png").write_bytes(bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c49444154789c63f8cfc000000301"
            "0100c9fe92ef0000000049454e44ae426082"))
        one.items = json.loads(json.dumps(attached))
    kept = imagefiles.capture(agent)
    assert kept == imagefiles.capture(direct) and kept[0]["content"][0]["type"] == "image"
    assert kept[0]["content"][0]["source"]["url"].startswith(imagefiles.PREFIX)


def test_the_prompt_the_tools_and_the_prices_are_the_anthropic_providers(home, key, tmp_path):
    through, direct = agent_of(tmp_path / "a", **KEY_ROUTE), agent_of(tmp_path / "b", provider="anthropic")
    assert through.prompt == direct.prompt.replace(str(direct.h), str(through.h))
    assert through.provider.tools(through.tools) == direct.provider.tools(direct.tools)
    assert through.tools == direct.tools
    assert sessions.DEFAULT_MODELS["claude-agent"] == sessions.DEFAULT_MODELS["anthropic"]
    assert providers.key_env(through.cfg, through.provider) == "ANTHROPIC_API_KEY"
    assert through.provider.api_base == direct.provider.api_base


# ---- the command line --------------------------------------------------------------------------------------------- #

def test_the_command_line_takes_the_provider_by_name(home, key, tmp_path):
    parser_choices = list(providers.PROVIDERS)
    assert "claude-agent" in parser_choices
    made = sessions.new_config(tmp_path, interactive=False, overrides={"provider": "claude-agent"})
    assert (made["provider"], made["auth"], made["api_key_env"]) == ("claude-agent", "auto", "ANTHROPIC_API_KEY")
    assert made["model"] == "claude-opus-5-5" and made["api_base"] == providers.Anthropic.api_base
    assert sessions.credentials_problem(made) is None
    # No option of the command line names the sign-in: it is a setting the person writes by hand.
    assert "claude_code" not in json.dumps(made) and "claude_code" not in " ".join(cli.KEY_SERVICES)


def test_models_on_the_command_line_come_from_the_api_with_a_key_and_from_claude_code_with_its_sign_in(
        home, key, monkeypatch, capsys):
    asked = listing(monkeypatch)
    listed = []
    monkeypatch.setattr(sessions, "refresh_models", lambda token, base, provider, timeout=60: (
        listed.append((token, base, provider)), [{"slug": "claude-from-the-api", "display_name": "From the API"}])[1])
    args = argparse.Namespace(provider=None, sync=False, catalog_url=None)
    settings(home, **KEY_ROUTE)
    assert cli.cmd_models(args) == 0
    assert "claude-from-the-api" in capsys.readouterr().out and asked == []
    assert listed == [(key, providers.Anthropic.api_base, "claude-agent")]
    # The sign-in: only what Claude Code names, and the key in the shell is not used to ask anyone.
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    for written in (SIGN_IN, {"provider": "anthropic", "claude_agent": "sign_in"}):
        settings(home, **written)
        assert cli.cmd_models(args) == 0
        assert capsys.readouterr().out.split() == ["claude-opus-5-5", "claude-haiku-5-5"]
    assert len(asked) == 2 and len(listed) == 1 and all(cfg["auth"] == "claude_code" for cfg in asked)
    # Off, or refused: said, and nothing is listed from anywhere else in its place.
    listing(monkeypatch, claude_turn.ClaudeTurnError(claude_turn.SIGN_IN_OFF))
    assert cli.cmd_models(args) == 1
    said = capsys.readouterr()
    assert said.out == "" and "not a route Freehand offers" in said.err and len(listed) == 1


# ---- the terminal interface --------------------------------------------------------------------------------------- #

def test_the_interface_says_which_credential_pays(home, key, tmp_path, monkeypatch):
    through = agent_of(tmp_path / "key", **KEY_ROUTE)
    assert ui.service_text(through.cfg) == "Anthropic API (Claude Code)"
    assert ui.plan_text(through) == "Anthropic API through Claude Code · ANTHROPIC_API_KEY in the environment"
    assert ui.service_text(through.cfg) not in ui.PLAN_SERVICES            # billed by the token
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert ui.plan_text(through) == "Anthropic API through Claude Code · no key: freehand login anthropic"
    signed = agent_of(tmp_path / "sign-in", **SIGN_IN)
    assert ui.service_text(signed.cfg) == ui.CLAUDE_CODE_SIGN_IN and ui.CLAUDE_CODE_SIGN_IN in ui.PLAN_SERVICES
    assert "Claude Code's own sign-in" in ui.plan_text(signed) and "not a route Freehand offers" in ui.plan_text(signed)
    # The older spelling reads the same, before a session has loaded it or after.
    assert ui.service_text({"provider": "anthropic", "claude_agent": "sign_in"}) == ui.CLAUDE_CODE_SIGN_IN
    assert ui.service_text({"provider": "anthropic", "claude_agent": True}) == "Anthropic API (Claude Code)"
    assert ui.service_text({"provider": "anthropic"}) == "Anthropic API"
    # Under a plan the session's cost is what it would be at API prices, not a bill.
    for one, auth in ((through, "api_key"), (signed, "claude_code")):
        one.meta.update(auth=auth, cost_usd=1.5, input_tokens=10, cost_known=True)
    assert ui.cost_text(through) == "$1.50" and ui.cost_text(signed) == "≈$1.50 at API prices"


def test_the_plan_is_shown_as_claude_code_last_reported_it_and_never_made_up(home, key, tmp_path):
    through = agent_of(tmp_path / "key", **KEY_ROUTE)
    assert ui.plan_state_text(through) == ""                 # a key has no plan, and none is invented
    through.provider.claude_agent()
    assert ui.plan_state_text(through) == ""                 # nor before the first reply
    signed = agent_of(tmp_path / "sign-in", **SIGN_IN)
    resets = time.time() + 3600
    signed.provider.claude_agent().plan = {"status": "allowed_warning", "rateLimitType": "five_hour",
                                           "utilization": 0.87, "resetsAt": resets, "overageStatus": "rejected"}
    said = ui.plan_state_text(signed)
    assert said.startswith("Claude plan, as Claude Code last reported it: ")
    assert said.split(": ", 1)[1].split(" · ") == [
        "status allowed_warning", "window five_hour", "87% used",
        "resets " + time.strftime("%Y-%m-%d %H:%M", time.localtime(resets)), "extra usage rejected"]
    signed.provider.claude_agent().plan = {"status": "allowed", "isUsingOverage": True}
    assert ui.plan_state_text(signed).endswith("status allowed · billed as extra usage")
    signed.provider.claude_agent().plan = {"somethingNew": 1}        # fields it does not know are not guessed at
    assert ui.plan_state_text(signed) == ""
    # What its usage report says of each window, and whether extra usage is on: percentages and times as given.
    signed.provider.claude_agent().plan = {
        "windows": {"seven_day": {"used": 19.4}, "five_hour": {"used": 48, "resets": "2026-12-19T18:00:00Z"},
                    "seven_day_opus": {"used": "?"}, "made_up": {"used": 5}}, "extraUsageEnabled": False}
    assert ui.plan_state_text(signed).split(": ", 1)[1].split(" · ") == [
        "five-hour window 48% used, resets " + time.strftime("%Y-%m-%d %H:%M", time.localtime(1797703200)),
        "week 19% used", "extra usage off"]
    signed.provider.claude_agent().plan = {"windows": {"five_hour": {"used": 100}}, "extraUsageEnabled": True}
    assert ui.plan_state_text(signed).endswith(": five-hour window 100% used · extra usage on")
    # And of each limit it keeps for one model, under its own name for that model.
    signed.provider.claude_agent().plan = {
        "windows": {"seven_day": {"used": 21}, "seven_day_opus": {"used": 100}},
        "models": [{"name": "Fable", "used": 40.4, "resets": "2026-12-19T18:00:00Z"}, {"name": "Sonnet", "used": "?"},
                   {"used": 3}, "Opus"], "extraUsageEnabled": False}
    assert ui.plan_state_text(signed).split(": ", 1)[1].split(" · ") == [
        "week 21% used", "week of Opus 100% used",
        "Fable 40% used, resets " + time.strftime("%Y-%m-%d %H:%M", time.localtime(1797703200)), "extra usage off"]


def test_the_model_picker_lists_what_the_route_can_name(home, key, tmp_path, monkeypatch):
    asked = listing(monkeypatch)
    listed = []
    monkeypatch.setattr(sessions, "refresh_models", lambda token, base, provider, timeout=60: (
        listed.append((token, provider)), [{"slug": "claude-from-the-api"}])[1])
    through = sessions.new_config(tmp_path, interactive=True, overrides={"provider": "claude-agent"})
    assert ui._fetch_models(through) == ["claude-from-the-api"] and listed == [(key, "claude-agent")] and asked == []
    signed = {**through, "auth": "claude_code"}
    assert ui._fetch_models(signed) == ["claude-opus-5-5", "claude-haiku-5-5"] and len(listed) == 1
    # Refused or off: Freehand's own advice, and no list from the API in its place.
    listing(monkeypatch, claude_turn.ClaudeTurnError(claude_turn.SIGN_IN_OFF))
    with pytest.raises(connections.DiscoveryGuidance, match="not a route Freehand offers"):
        ui._fetch_models(signed)
    assert len(listed) == 1
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(connections.DiscoveryGuidance, match="No Anthropic API key"):
        ui._fetch_models(through)


# ---- connections, the web interface and exports ------------------------------------------------------------------- #

def test_a_connection_can_name_the_provider_with_a_key_and_nothing_else(home, key, monkeypatch):
    assert connections.validate({"provider": "claude-agent"})["provider"] == "claude-agent"
    assert connections.validate({"provider": "claude-agent", "auth": "api_key"})["auth"] == "api_key"
    assert connections.label({"provider": "claude-agent"}) == "Anthropic (Claude Code runtime)"
    # The web interface and saved connections cannot choose the sign-in, a gateway, or no key at all.
    for refused in ({"auth": "claude_code"}, {"auth": "none"}, {"auth": "chatgpt"}, {"auth": "google"},
                    {"request_extra": {"temperature": 0}},
                    {"gateway": {"api_base": "http://127.0.0.1:4000/v1", "api_key_env": "GATEWAY_KEY"}}):
        with pytest.raises(workbench.WorkbenchError):
            connections.validate({"provider": "claude-agent", **refused})
    with pytest.raises(workbench.WorkbenchError, match="Unknown authentication method"):
        workbench.validate_advanced({"auth": "claude_code"})
    workbench.validate_advanced({"provider": "claude-agent"})
    assert connections.credential({"provider": "claude-agent"}) == {
        "source": "environment", "variable": "ANTHROPIC_API_KEY", "ready": True, "saved": False}
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert connections.credential({"provider": "claude-agent"})["ready"] is False


def test_settings_written_by_hand_for_the_sign_in_are_shown_and_never_listed_as_a_credential(home, key, monkeypatch):
    settings(home, **SIGN_IN)
    # Shown as what they are, and nothing of the sign-in is held or named: only whether the person turned it on.
    assert connections.credential(SIGN_IN) == {"source": "", "variable": "", "ready": False, "saved": False}
    overview = connections.overview()
    (shown,) = overview["items"]
    assert shown["config"]["provider"] == "claude-agent" and shown["config"]["auth"] == "claude_code"
    assert shown["credential"]["ready"] is False and shown["name"] == "Anthropic (Claude Code runtime)"
    monkeypatch.setenv(claude_turn.SIGN_IN_SWITCH, "1")
    assert connections.credential(SIGN_IN) == {"source": "sign-in", "variable": "", "ready": True, "saved": False}
    # No preset offers the provider's sign-in, and the row of credentials is Anthropic's key or none.
    assert not [preset for preset in overview["presets"] if preset["config"].get("auth") == "claude_code"]
    assert Hub.current_service(SIGN_IN) is None
    assert Hub.current_service(KEY_ROUTE) == "anthropic"
    assert Hub.current_service({**KEY_ROUTE, "api_base": "http://127.0.0.1:4000"}) is None
    assert Hub.current_service({"provider": "anthropic"}) == "anthropic"
    assert (home / "config.json").read_text() == json.dumps(SIGN_IN)       # looking changed nothing


def test_an_export_marks_a_plans_cost_as_an_estimate(home, key, tmp_path):
    shown = {}
    for name, config, auth in (("key", KEY_ROUTE, "api_key"), ("sign-in", SIGN_IN, "claude_code")):
        agent = agent_of(tmp_path / name, **config)
        agent.meta.update(auth=auth, cost_usd=1.5, input_tokens=10, cost_known=True)
        agent.save_meta()
        (agent.h / "session.json").write_text(json.dumps({"title": name, "cwd": agent.cfg["workdir"]}))
        shown[name] = export.export_html(agent.h)
    # Billed by the token, the cost is the cost; under a plan it is what the tokens would cost, and says so.
    assert ">Cost<" in shown["key"] and "$1.50" in shown["key"] and "≈$1.50" not in shown["key"]
    assert "Cost at API prices" in shown["sign-in"] and "≈$1.50" in shown["sign-in"]
    assert ui.PLAN_AUTH == ("chatgpt", "claude_code")


def test_a_headless_run_names_claude_codes_sign_in_with_auth_and_the_switch_still_decides(home, tmp_path, monkeypatch, capsys):
    # `freehand --provider claude-agent --auth claude_code -p TASK` (2026-12-20, Sanket's fork: the same option `freehand acp`
    # has): the session asks for Claude Code's own sign-in, not a key, and with the switch off nothing is sent
    work = tmp_path / "work"; work.mkdir(); monkeypatch.chdir(work)
    sessions.set_trust(work, True)
    rc = cli.main(["--provider", "claude-agent", "--auth", "claude_code", "--model", "claude-haiku-5-5", "-p", "say hi"])
    said = capsys.readouterr()
    assert rc != 0
    assert "not a route Freehand offers" in said.err + said.out and "No Anthropic API key" not in said.err + said.out
