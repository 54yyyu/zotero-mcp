"""Collection selection and filing in cross-library copies."""

from unittest.mock import Mock

import pytest
from _full_db import FullDb
from conftest import DummyContext, FakeZotero
from pyzotero.errors import TooManyRequestsError

from zotero_mcp import client as _client
from zotero_mcp import library as _library
from zotero_mcp.local_db import LocalZoteroReader
from zotero_mcp.tools import _helpers
from zotero_mcp.tools.write import copy_items_between_libraries

SOURCE_COLLECTION = "SRCOLL01"
TARGET_COLLECTION = "DSTCOL01"


def _item(key, item_type="journalArticle", **data):
    return {"key": key, "data": {"key": key, "itemType": item_type, "title": key, **data}}


@pytest.fixture
def libraries(monkeypatch):
    source = FakeZotero()
    target = FakeZotero()
    source.collection = Mock(return_value={"key": SOURCE_COLLECTION, "data": {"name": "Manuscript references"}})
    target.collection = Mock(return_value={"key": TARGET_COLLECTION, "data": {"name": "Shared references"}})
    target.addto_collection = Mock(return_value=True)
    target.create_items = Mock(wraps=target.create_items)

    def active_client():
        return target if _client.get_active_library().get("library_id") == "6069773" else source

    monkeypatch.setenv("ZOTERO_BACKEND", "api")
    monkeypatch.setattr("zotero_mcp.utils.is_local_mode", lambda: False)
    monkeypatch.setattr(_client, "get_zotero_client", active_client)
    monkeypatch.setattr(_helpers, "_get_write_client", lambda ctx: (target, target))
    return source, target


def _copy(**kwargs):
    kwargs.setdefault("copy_attachments", False)
    return copy_items_between_libraries(
        source_library_id="0", target_library_id="6069773", ctx=DummyContext(), **kwargs
    )


def test_collection_copy_reads_all_pages_and_files_parent_with_child_note(libraries):
    source, target = libraries
    article = _item("ARTICLE1", collections=[SOURCE_COLLECTION, "OTHERCOL"])
    note = _item("CHILD001", "note", parentItem="ARTICLE1", note="A note for coauthors")
    source._items = [article, note]
    source._children = {"ARTICLE1": [note, _item("CHILD002", "attachment", parentItem="ARTICLE1")]}
    first_page = [_item(f"NOTEA{i:03}", "note", collections=[SOURCE_COLLECTION]) for i in range(100)]
    source.collection_items = Mock(
        side_effect=[first_page, [article, note, _item("UNFILED1"), _item("REMOVED1", deleted=1)]]
    )

    result = _copy(source_collection_key=SOURCE_COLLECTION, target_collection_key=TARGET_COLLECTION)

    assert [c.kwargs["start"] for c in source.collection_items.call_args_list] == [0, 100]
    assert len(target.created) == 2
    assert target.created[0]["collections"] == [TARGET_COLLECTION]
    assert target.created[1]["parentItem"] == "KEY0000"
    assert target.created[1]["note"] == "A note for coauthors"
    assert "**Target collection:** `DSTCOL01`" in result
    assert "**Notes copied:** 1" in result
    assert article["data"]["collections"] == [SOURCE_COLLECTION, "OTHERCOL"]


@pytest.mark.parametrize("if_exists", ["file", "skip"])
def test_file_places_an_existing_match_in_target_collection_without_tags(libraries, monkeypatch, if_exists):
    source, target = libraries
    source._items = [_item("ARTICLE1", collections=[SOURCE_COLLECTION], DOI="10.1234/example")]
    target._items = [_item("MATCH001", collections=["SAVED001"])]
    monkeypatch.setattr(_helpers, "find_existing_items", lambda *a, **kw: target._items)

    result = _copy(
        source_collection_key=SOURCE_COLLECTION,
        target_collection_key=TARGET_COLLECTION,
        copy_tags=False,
        if_exists=if_exists,
    )

    target.create_items.assert_not_called()
    if if_exists == "file":
        target.addto_collection.assert_called_once_with(TARGET_COLLECTION, target._items[0])
        assert "**Status:** Reused" in result
    else:
        target.addto_collection.assert_not_called()
        assert "**Status:** Skipped" in result


def test_collection_can_copy_a_child_attachment(libraries):
    source, target = libraries
    link = _item(
        "CHILD001", "attachment", parentItem="ARTICLE1", linkMode="linked_url", url="https://example.test/paper"
    )
    source._items = [_item("ARTICLE1", collections=[SOURCE_COLLECTION])]
    source._children = {"ARTICLE1": [link]}

    result = _copy(
        source_collection_key=SOURCE_COLLECTION, target_collection_key=TARGET_COLLECTION, copy_attachments=True
    )

    assert target.created[0]["collections"] == [TARGET_COLLECTION]
    assert target.created[1]["parentItem"] == "KEY0000"
    assert target.created[1]["url"] == "https://example.test/paper"
    assert "**Attachments copied:** 1" in result


def test_collection_copy_uses_sqlite_memberships_and_excludes_subcollections(libraries, monkeypatch, tmp_path):
    source, target = libraries
    db = FullDb(tmp_path / "zotero.sqlite")
    db.collection(SOURCE_COLLECTION)
    db.collection("SUBCOLL1", parent=SOURCE_COLLECTION)
    paper = db.item("ARTICLE1", fields={"title": "Shared paper"}, collections=(SOURCE_COLLECTION,))
    db.item("CHILD001", "note", parent=paper, note="Child note")
    db.item("ARTICLE2", fields={"title": "Only in subcollection"}, collections=("SUBCOLL1",))
    active = _client.get_active_library()

    with LocalZoteroReader(db_path=db.done()) as reader:
        monkeypatch.setenv("ZOTERO_BACKEND", "sqlite")
        monkeypatch.setattr(_library, "_sqlite_reader", lambda: reader)
        result = _copy(source_collection_key=SOURCE_COLLECTION, target_collection_key=TARGET_COLLECTION)

    source.collection.assert_not_called()
    assert [item["itemType"] for item in target.created] == ["journalArticle", "note"]
    assert target.created[0]["title"] == "Shared paper"
    assert target.created[1]["note"] == "Child note"
    assert "**Source Key:** `ARTICLE1`" in result
    assert _client.get_active_library() == active


def test_empty_collection_does_not_write_to_target(libraries):
    source, target = libraries
    source._items = [_item("UNFILED1", collections=["OTHERCOL"])]

    assert "No copyable items" in _copy(
        source_collection_key=SOURCE_COLLECTION, target_collection_key=TARGET_COLLECTION
    )

    target.collection.assert_not_called()
    target.create_items.assert_not_called()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"item_keys": ["ARTICLE1"], "source_collection_key": SOURCE_COLLECTION},
            "either item_keys or source_collection_key",
        ),
        ({"source_collection_key": SOURCE_COLLECTION}, "target_collection_key is required"),
        (
            {"source_collection_key": "bad/key", "target_collection_key": TARGET_COLLECTION},
            "Invalid source_collection_key",
        ),
    ],
)
def test_collection_input_errors_have_no_writes(libraries, kwargs, message):
    source, target = libraries

    assert message in _copy(**kwargs)
    source.collection.assert_not_called()
    target.collection.assert_not_called()
    target.create_items.assert_not_called()


@pytest.mark.parametrize("side", ["source", "target"])
def test_wrong_collection_is_rejected_before_writing(libraries, side):
    source, target = libraries
    source._items = [_item("ARTICLE1", collections=[SOURCE_COLLECTION])]
    rejected = source if side == "source" else target
    rejected.collection.return_value = {"key": "MISMAT01", "data": {"name": "Wrong collection"}}

    result = _copy(source_collection_key=SOURCE_COLLECTION, target_collection_key=TARGET_COLLECTION)

    assert f"{side} collection" in result.lower()
    target.create_items.assert_not_called()


def test_rate_limit_when_filing_preserves_target_key_and_stops_batch(libraries):
    source, target = libraries
    source._items = [_item("ARTICLE1"), _item("ARTICLE2")]
    target.addto_collection.side_effect = TooManyRequestsError("slow down")

    result = _copy(item_keys=["ARTICLE1", "ARTICLE2"], target_collection_key=TARGET_COLLECTION)

    assert "**Target Key:** `KEY0000`" in result
    assert "Not attempted:** `ARTICLE2`" in result
    assert "Stopped early" in result
    assert target.create_items.call_count == 1
