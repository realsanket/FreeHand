"""Fresh installs must retain the SDK authentication contract exercised by the provider tests."""
import ast
from importlib import metadata
import inspect
import json
from pathlib import Path
import re

from packaging.requirements import Requirement
import pytest

try:
    import tomllib
except ImportError:                                   # Python 3.10, where pytest brings tomli
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def settings():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def claude_agent_sdk_pin():
    """Where a checkout takes the Claude Agent SDK of the claude-agent provider from, and which commit of it."""
    return settings()["tool"]["uv"]["sources"]["claude-agent-sdk"]


@pytest.mark.parametrize("version,allowed", [
    ("1.12.0", False), ("1.13.0", True), ("1.99.0", True), ("2.0.0", False), ("2.16.0", False),
])
def test_anthropic_dependency_preserves_the_supported_api_key_contract(version, allowed):
    source = (ROOT / "pyproject.toml").read_text()
    dependencies = ast.literal_eval(re.search(r"(?ms)^dependencies = (\[.*?\])", source).group(1))
    requirement = next(Requirement(value) for value in dependencies if Requirement(value).name == "anthropic")
    assert requirement.specifier.contains(version) is allowed


def test_a_checkout_installs_one_exact_commit_of_the_claude_agent_sdk():
    assert settings()["dependency-groups"]["claude-agent"] == ["claude-agent-sdk"]
    pin = claude_agent_sdk_pin()
    # A commit, in full. A branch or a tag can be moved, and then the same command installs something else.
    assert set(pin) == {"git", "rev"} and re.fullmatch(r"[0-9a-f]{40}", pin["rev"])
    locked, = [package for package in tomllib.loads((ROOT / "uv.lock").read_text())["package"]
               if package["name"] == "claude-agent-sdk"]
    assert locked["source"] == {"git": f"{pin['git']}?rev={pin['rev']}#{pin['rev']}"}


def test_the_published_package_names_no_claude_agent_sdk():
    """An extra would install the released SDK, which has no single_inference(), and would offer to everyone who
    installs Freehand a provider that is not released. The group exists in a checkout only."""
    project = settings()["project"]
    named = [*project["dependencies"], *sum(project["optional-dependencies"].values(), [])]
    assert "claude-agent-sdk" not in {Requirement(value).name for value in named}
    assert not [extra for extra in project["optional-dependencies"] if "claude" in extra]


def test_the_commit_a_checkout_installs_is_an_sdk_the_claude_agent_provider_can_use():
    sdk = pytest.importorskip("claude_agent_sdk")
    try:
        origin = json.loads(metadata.distribution("claude-agent-sdk").read_text("direct_url.json") or "{}")
    except metadata.PackageNotFoundError:
        origin = {}
    if origin.get("vcs_info", {}).get("commit_id") != claude_agent_sdk_pin()["rev"]:
        pytest.skip("The Claude Agent SDK installed here is not the commit that pyproject.toml names")
    # What Freehand's adapter asks of it by name (src/freehand/claude_turn.py); without one of these it refuses.
    takes = set(inspect.signature(sdk.single_inference).parameters)
    assert {"session_on_disk", "session_records", "plan_usage", "accepted_versions"} <= takes
    assert hasattr(sdk, "claude_code_version") and hasattr(sdk, "remove_orphaned_sessions")
    assert sdk.TESTED_CLAUDE_CODE_VERSIONS

