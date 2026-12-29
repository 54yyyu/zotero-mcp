"""A tool call runs in the library that holds the keys it was given.

Zotero keys are per library, and a tool call carries only the key, so an item
in a group library answered "No item found" unless the caller had switched
to that group first.
"""

import asyncio
import json
import sqlite3
import threading

import pytest

from zotero_mcp import client as _client
from zotero_mcp import library_routing as routing
from zotero_mcp.local_db import LocalZoteroReader

MINE, MINE_2, MY_COLL = "MYITEM22", "MYITEM33", "MYCOLL22"
LAB, LAB_COLL = "LABITEM2", "LABCALL2"
OTHER = "THERITEM"
SHARED_KEY = "SAMEKEY2"  # the same key in both groups
FEED = "FEEDITEM"
LAB_ID, OTHER_ID = 7777777, 8888888


@pytest.fixture
def library_db(tmp_path, monkeypatch):
    path = tmp_path / "zotero.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(f"""
        CREATE TABLE libraries (libraryID INTEGER PRIMARY KEY, type TEXT);
        CREATE TABLE groups (groupID INTEGER PRIMARY KEY, libraryID INT, name TEXT);
        CREATE TABLE items (itemID INTEGER PRIMARY KEY, libraryID INT, key TEXT, UNIQUE (libraryID, key));
        CREATE TABLE collections (collectionID INTEGER PRIMARY KEY, libraryID INT, key TEXT, UNIQUE (libraryID, key));
        INSERT INTO libraries VALUES (1, 'user'), (2, 'group'), (3, 'group'), (4, 'feed');
        INSERT INTO groups VALUES ({LAB_ID}, 2, 'Lab Shared'), ({OTHER_ID}, 3, 'Other');
        INSERT INTO items (libraryID, key) VALUES
            (1, '{MINE}'), (1, '{MINE_2}'), (2, '{LAB}'), (3, '{OTHER}'),
            (2, '{SHARED_KEY}'), (3, '{SHARED_KEY}'), (4, '{FEED}');
        INSERT INTO collections (libraryID, key) VALUES (1, '{MY_COLL}'), (2, '{LAB_COLL}');
    """)
    conn.commit()
    conn.close()
    monkeypatch.setenv("ZOTERO_LOCAL", "true")
    monkeypatch.setenv("ZOTERO_DB_PATH", str(path))
    for var in ("ZOTERO_LIBRARY_ID", "ZOTERO_LIBRARY_TYPE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(_client, "_active_library_override", {})
    return path


def test_find_key_libraries_covers_items_and_collections_but_not_feeds(library_db):
    with LocalZoteroReader(db_path=str(library_db)) as reader:
        assert reader.find_key_libraries([MINE, LAB, LAB_COLL, SHARED_KEY, FEED, "NQTTHERE"]) == {
            MINE: {0: "My Library"},
            LAB: {LAB_ID: "Lab Shared"},
            LAB_COLL: {LAB_ID: "Lab Shared"},
            SHARED_KEY: {LAB_ID: "Lab Shared", OTHER_ID: "Other"},
        }
        assert reader.find_key_libraries([]) == {}


@pytest.mark.parametrize("arguments", [
    {"item_key": LAB},
    {"attachment_key": LAB, "page": 1, "text": "x"},
    {"annotation_key": LAB},
    {"collection_key": LAB_COLL},
    {"item_keys": [LAB], "add_to": [LAB_COLL]},
    {"item_keys": json.dumps([LAB])},
    {"item_keys": f"{LAB}, {LAB_COLL}"},
    {"source": "10.1/x", "collections": [LAB_COLL]},
    {"item_keys": [LAB, "NQTTHERE"]},  # the missing key is the tool's to report
    {"item_keys": [LAB, SHARED_KEY]},  # only one library holds both
])
def test_a_group_key_names_its_library(library_db, arguments):
    assert routing.library_of_call(arguments) == ((LAB_ID, "Lab Shared"), "")


@pytest.mark.parametrize("arguments", [
    {},
    {"query": LAB},                               # not a key parameter
    {"item_key": MINE},                           # already in the active library
    {"item_key": SHARED_KEY},                     # ambiguous
    {"item_key": "NQTTHERE"},                     # nowhere
    {"item_key": FEED},
    {"add_to": ["Reading list", "Lab/Papers"]},   # names, not keys
    {"item_keys": "[not json"},
    {"item_keys": [LAB], "target_library_id": "0"},  # names its libraries itself
])
def test_a_call_with_anything_to_guess_is_left_alone(library_db, arguments):
    assert routing.library_of_call(arguments) == (None, "")


@pytest.mark.parametrize("arguments", [
    {"item_keys": [MINE], "add_to": [LAB_COLL]},
    {"item_keys": [LAB, OTHER]},
])
def test_keys_in_different_libraries_are_explained_not_routed(library_db, arguments):
    """Filing a personal item into a shared collection needs a copy first."""
    found = routing.library_of_call(arguments)
    assert found.target is None
    assert f'"Lab Shared" (groupID={LAB_ID})' in found.note
    assert "zotero_copy_items_between_libraries" in found.note

    answer = routing.follow_keys(lambda **_: "Error: Collection not found")(**arguments)
    assert answer == f"Error: Collection not found\n\n{found.note}"


def test_the_split_note_says_how_to_enable_the_copy_tool_only_when_it_is_off(library_db, monkeypatch):
    arguments = {"item_keys": [MINE], "add_to": [LAB_COLL]}
    monkeypatch.delenv("ZOTERO_MCP_TOOLSETS", raising=False)
    assert "ZOTERO_MCP_TOOLSETS=default,libraries-copy" in routing.library_of_call(arguments).note
    monkeypatch.setenv("ZOTERO_MCP_TOOLSETS", "all")
    assert "ZOTERO_MCP_TOOLSETS" not in routing.library_of_call(arguments).note


def test_routing_is_relative_to_the_active_library(library_db):
    _client.set_active_library(str(LAB_ID), "group")
    assert routing.library_of_call({"item_key": LAB}).target is None
    assert routing.library_of_call({"item_key": MINE}).target == (0, "My Library")


def test_web_mode_is_unchanged(library_db, monkeypatch):
    monkeypatch.delenv("ZOTERO_LOCAL")
    assert routing.library_of_call({"item_key": LAB}).target is None


def test_the_call_runs_there_and_the_active_library_stays(library_db):
    seen = []

    @routing.follow_keys
    def tool(item_key):
        seen.append((_client.get_active_group_id(), _client.get_active_library()))
        return "found"

    assert tool(item_key=LAB) == f'found\n\n**Library:** group library "Lab Shared" (groupID={LAB_ID})'
    assert tool(item_key=MINE) == "found"
    assert seen == [(LAB_ID, {"library_id": str(LAB_ID), "library_type": "group"}), (0, {})]
    assert _client.get_active_library() == {}


def test_the_library_is_restored_when_the_tool_raises(library_db):
    @routing.follow_keys
    def tool(item_key):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        tool(item_key=LAB)
    assert _client.get_active_group_id() == 0


@pytest.mark.parametrize("answer", ['{"a": 1}', "[1]", None, {"a": 1}])
def test_only_prose_answers_are_annotated(library_db, answer):
    assert routing.follow_keys(lambda item_key: answer)(item_key=LAB) == answer


def test_a_failed_lookup_never_fails_the_call(library_db, monkeypatch):
    monkeypatch.setenv("ZOTERO_DB_PATH", str(library_db))
    library_db.write_bytes(b"not a database")
    assert routing.follow_keys(lambda item_key: "ran")(item_key=LAB) == "ran"


def test_switching_inside_a_routed_call_ends_with_it(library_db):
    """Write tools scope their steps with temporary_active_library."""
    with _client.call_library(str(LAB_ID), "group"):
        with _client.temporary_active_library(str(OTHER_ID), "group"):
            assert _client.get_active_group_id() == OTHER_ID
        assert _client.get_active_group_id() == LAB_ID
        _client.clear_active_library()
        assert _client.get_active_group_id() == 0
    assert _client._active_library_override == {}


def test_a_routed_call_is_invisible_to_one_running_alongside(library_db):
    inside, release, other = threading.Event(), threading.Event(), []

    @routing.follow_keys
    def slow(item_key):
        inside.set()
        assert release.wait(5)
        return "done"

    routed = threading.Thread(target=slow, kwargs={"item_key": LAB})
    routed.start()
    assert inside.wait(5)
    other.append(_client.get_active_group_id())
    release.set()
    routed.join(5)
    assert other == [0]


def test_registered_tools_follow_keys_and_keep_their_schema(library_db):
    fastmcp = pytest.importorskip("fastmcp")
    from zotero_mcp._app import _ZoteroMCP
    from zotero_mcp._context import Context

    server = _ZoteroMCP("routing probe")

    @server.tool(name="probe", description="probe")
    def probe(item_key: str, *, ctx: Context) -> str:
        return f"group {_client.get_active_group_id()}"

    async def run():
        async with fastmcp.Client(server) as client:
            (tool,) = await client.list_tools()
            schema = tool.input_schema if hasattr(tool, "input_schema") else tool.inputSchema
            return schema, [
                (await client.call_tool("probe", {"item_key": key})).content[0].text
                for key in (LAB, MINE)
            ]

    schema, (lab, mine) = asyncio.run(run())
    assert list(schema["properties"]) == ["item_key"]
    assert lab.startswith(f"group {LAB_ID}\n") and "Lab Shared" in lab
    assert mine == "group 0"
