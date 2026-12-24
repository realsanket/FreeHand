"""Sharing an export must not bring back discarded messages or attachments."""
from __future__ import annotations

import base64
import json
import re

import pytest

from freehand import export, session
from freehand.runtime.agent import Agent


@pytest.mark.parametrize("separator", [" ", "\u2028", "\u2029", "\x85"])
def test_markdown_rewinds_before_rendering_even_with_unicode_separators(tmp_path, separator):
    d = session.create(tmp_path, interactive=True)
    a = Agent(d)
    a.journal("user", text="First")
    a.journal("user", text="Kept follow-up", queued=True)
    a.journal("user", text="Kept context", context_only=True)
    a.journal("user", text=f"Discard{separator}this")
    a.journal("assistant", text="Discarded answer")
    a.journal("user", text="Discarded follow-up", queued=True)
    a.journal("tool_call", tool="bash", args=json.dumps({"command": "echo Discarded"}))
    a.journal("rewind", users=1)
    a.journal("user", text="Discarded replacement")
    a.journal("rewind", users=1)
    a.journal("user", text="Final version")
    text = session.export_markdown(d)
    assert "Discard" not in text and "````console" not in text
    assert "Kept follow-up" in text and "Kept context" in text and "Final version" in text


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("branch", [False, True])
def test_html_uses_original_image_numbers_even_when_messages_share_a_timestamp(tmp_path, missing, branch):
    d = session.create(tmp_path, interactive=True)
    images = [b"\x89PNG\r\n\x1a\n" + bytes([i]) * 32 for i in range(4)]
    first = export.store_image(d, images[0])
    for data in images[1:3]:
        export.store_image(d, data)
    if missing:
        first.unlink()
    agent = Agent(d)
    agent.journal("user", text="First", images=1, ts=1)
    agent.journal("user", text="Discarded", images=2, ts=1)
    if branch:
        d = session.fork(d, rewind_users=1)
        agent = Agent(d)
    else:
        agent.journal("rewind", users=1)
    export.store_image(d, images[3])
    agent.journal("user", text="Replacement", images=1, ts=1)
    page = export.export_html(d)
    embedded = [base64.b64decode(data) for data in re.findall(r'src="data:image/png;base64,([^"]+)"', page)]
    assert "Discarded" not in page and "Replacement" in page
    assert embedded == ([images[3]] if missing else [images[0], images[3]])


def test_rewind_to_start_discards_all_previous_turns(tmp_path):
    d = session.create(tmp_path, interactive=True)
    agent = Agent(d)
    agent.journal("user", text="Discarded")
    agent.journal("assistant", text="Discarded answer")
    agent.journal("rewind", users=0)
    agent.journal("user", text="New conversation")
    for text in (session.export_markdown(d), export.export_html(d)):
        assert "Discarded" not in text and "New conversation" in text
