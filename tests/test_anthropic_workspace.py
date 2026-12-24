"""A key that is not scoped to one workspace (an organization's Console key) names the workspace on every request: with
ANTHROPIC_WORKSPACE_ID set, the Anthropic client sends the anthropic-workspace-id header (Anthropic answers HTTP 400 without it)."""
from freehand.runtime import providers


def test_the_workspace_header_is_sent_when_the_variable_is_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "wrkspc_example")
    c = providers.anthropic_client("sk-test", "https://api.anthropic.com")
    assert c.default_headers.get("anthropic-workspace-id") == "wrkspc_example"


def test_no_header_without_the_variable(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_WORKSPACE_ID", raising=False)
    c = providers.anthropic_client("sk-test", "https://api.anthropic.com")
    assert "anthropic-workspace-id" not in c.default_headers
