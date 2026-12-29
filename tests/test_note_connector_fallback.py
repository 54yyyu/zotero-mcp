"""The connector fallback for notes is only for Zotero without local writes.

``/connector/saveItems`` ignores ``parentItem`` and saves into whatever is
selected in Zotero. Used on Zotero 10, where one authorization would attach
the note to the paper, it left stray notes in unrelated libraries instead of
saying what was missing.
"""

import time

import pytest
from conftest import FakeZotero

from zotero_mcp import client as _client
from zotero_mcp.tools import annotations


@pytest.fixture
def connector(monkeypatch):
    """Local mode, nothing authorized. Returns the connector calls made."""
    calls = []

    class Created:
        status_code = 201

    zot = FakeZotero()
    monkeypatch.setattr(zot, "item", lambda key: {"key": key, "data": {"title": "Paper"}}, raising=False)
    monkeypatch.setenv("ZOTERO_LOCAL", "true")
    for var in ("ZOTERO_API_KEY", "ZOTERO_LIBRARY_ID", "ZOTERO_LIBRARY_TYPE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(_client, "_active_library_override", {})
    monkeypatch.setattr(_client, "get_zotero_client", lambda: zot)
    monkeypatch.setattr(annotations.requests, "post", lambda *a, **k: calls.append(k["json"]) or Created())
    return calls


def _create(ctx):
    return annotations.create_note("PAPER222", "", "text", ctx=ctx)


def test_zotero_10_asks_for_authorization_and_creates_nothing(connector, monkeypatch, dummy_ctx):
    monkeypatch.setattr(
        _client, "_local_probe_cache", {"server_id": "abc", "checked_at": time.monotonic()}
    )
    answer = _create(dummy_ctx)
    assert answer.startswith("Error")
    assert "zotero_authorize_local_writes" in answer
    assert connector == []


def test_a_group_item_never_goes_through_the_connector(connector, dummy_ctx):
    with _client.call_library("7777777", "group"):
        assert _create(dummy_ctx).startswith("Error")
    assert connector == []


def test_an_older_zotero_still_gets_its_standalone_note(connector, dummy_ctx):
    assert "standalone note" in _create(dummy_ctx)
    assert len(connector) == 1
