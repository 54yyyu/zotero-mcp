"""get_existing_ids raises on a read error instead of answering "none of them"."""

import pytest

from zotero_mcp.chroma_client import ChromaClient
from zotero_mcp.semantic_search import ZoteroSemanticSearch


class _FailingCollection:
    def get(self, **_kwargs):
        raise RuntimeError("Error executing plan: Internal error: database is locked")


def _client():
    client = object.__new__(ChromaClient)
    client._group_existing = lambda ids: [(_FailingCollection(), ids)] if ids else []
    return client


def test_a_read_error_is_raised_not_read_as_absent():
    with pytest.raises(RuntimeError):
        _client().get_existing_ids(["ITEMKEY1#0"])


def test_a_failed_check_after_a_delete_still_warns(caplog):
    """The check after a delete was meant for this: an empty answer read as 'deleted'."""
    client = _client()
    client.prune_items_chunks = lambda _items: None  # the delete itself fails silently
    client.prune_item_chunks = lambda *_a: None
    search = object.__new__(ZoteroSemanticSearch)
    search.chroma_client = client
    search._undropped_passages = set()

    search._drop_replaced_passages(["ITEMKEY1"])

    assert search._undropped_passages == {"ITEMKEY1"}
    assert "Could not delete the old passages of ITEMKEY1" in caplog.text
