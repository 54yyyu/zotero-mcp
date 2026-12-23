"""Lookups that must not go through every passage of a large index.

At 1.5 million passages a query that starts at the metadata rows, or a
ChromaDB filter on them, takes about a minute, and one update ran several.
"""

import sqlite3

import pytest

pytest.importorskip("chromadb")

from zotero_mcp import chroma_client as cc
from zotero_mcp.chroma_client import ChromaClient, read_index_layout, read_passage_bearing_keys, read_passage_ids

NAME = "zotero_library"


class Client(ChromaClient):
    def _create_embedding_function(self):
        return None


def article(client, key, **meta):
    client.collection.upsert(ids=[key], embeddings=[[1.0, 0.0]], documents=[key],
                             metadatas=[{"item_key": key, "group_id": 0, **meta}])


def passages(client, key, count, *, collection=None, group_id=0, **meta):
    collection = collection or client._passages()
    collection.upsert(
        ids=[f"{key}#{n}" for n in range(count)],
        embeddings=[[1.0, 0.0]] * count,
        documents=[f"{key} text {n}" for n in range(count)],
        metadatas=[{"item_key": key, "chunk_index": n, "group_id": group_id, **meta} for n in range(count)],
    )


@pytest.fixture()
def client(tmp_path):
    client = Client(collection_name=NAME, persist_directory=str(tmp_path / "chroma"))
    article(client, "ITEM0001")
    article(client, "ATT00001", file_stamp="1:1", parent_hint="ITEM0001", text_truncated=True)
    article(client, "ATT00002", file_stamp="1:2", parent_hint="", group_id=42)
    passages(client, "ATT00001", 12, parent_hint="ITEM0001")
    passages(client, "ATT00002", 3, group_id=42, parent_hint="")
    # A key that has another as its prefix must not be caught with it.
    passages(client, "ATT000011", 2, parent_hint="")
    return client


def ids(client):
    return {i for i in client.get_all_ids() if "#" in i}


def passage_ids(client, keep, **kwargs):
    collection_id = str(client._passages().id)
    return set(read_passage_ids(client.persist_directory, collection_id, keep, **kwargs))


def test_read_passage_ids_finds_what_the_filter_finds(client):
    for key in ("ATT00001", "ATT00002", "ATT000011", "MISSING0"):
        for keep in (0, 2, 11, 50):
            wanted = client._passages().get(
                where={"$and": [{"item_key": key}, {"chunk_index": {"$gte": keep}}]}, include=[]
            )["ids"]
            assert passage_ids(client, {key: keep}) == set(wanted)
    assert passage_ids(client, {"ATT00002": 0}, group_id=0) == set()
    assert len(passage_ids(client, {"ATT00002": 0}, group_id=42)) == 3


@pytest.mark.parametrize("tables_readable", [True, False], ids=["by-id", "by-filter"])
def test_deletes_remove_the_same_passages_either_way(client, monkeypatch, tables_readable):
    if not tables_readable:
        def broken(*_args, **_kwargs):
            raise sqlite3.OperationalError("no such table: embeddings")
        monkeypatch.setattr(cc, "read_passage_ids", broken)

    assert len(client.passage_documents("ATT00001")) == 12
    client.prune_items_chunks({"ATT00001": 10, "ATT00002": 3})
    assert len(ids(client)) == 15
    client.prune_item_chunks("ATT00001", 4)
    assert len(ids(client)) == 9
    client.delete_item_chunks("ATT00002", group_id=0)
    assert len(ids(client)) == 9, "another library's passages were deleted"
    client.delete_item_chunks("ATT00001", group_id=0)
    assert ids(client) == {"ATT00002#0", "ATT00002#1", "ATT00002#2", "ATT000011#0", "ATT000011#1"}
    assert {"ATT00001", "ATT00002"} <= client.get_all_ids()


def test_a_delete_does_not_filter_the_passage_collection(client, monkeypatch):
    collection = client._passages()
    calls = []
    for name in ("get", "delete"):
        real = getattr(collection, name)

        def spy(*args, _real=real, **kwargs):
            calls.append(kwargs)
            return _real(*args, **kwargs)

        monkeypatch.setattr(collection, name, spy)

    client.delete_item_chunks("ATT00001", group_id=0)
    client.prune_items_chunks({"ATT00002": 1})

    assert calls and not any(kwargs.get("where") for kwargs in calls)


def test_a_long_id_list_is_deleted_in_parts(client, monkeypatch):
    monkeypatch.setattr(cc, "_ID_BATCH", 5)
    assert len(client.passage_documents("ATT00001")) == 12
    client.delete_item_chunks("ATT00001")
    assert not any(i.startswith("ATT00001#") for i in ids(client))


def test_the_layout_counts_article_records_and_libraries(client):
    layout = read_index_layout(client.persist_directory, NAME)
    assert layout["library_ids"] == [0, 42]
    assert layout["truncated_text_records"] == 1
    assert layout["passage_records"] == 17
    assert layout["passages_without_parent_hint"] == 0
    assert read_passage_bearing_keys(client.persist_directory, NAME) == {"ATT00001", "ATT00002"}


def test_a_passage_without_a_hint_is_counted(client):
    passages(client, "ATT00003", 2)
    assert read_index_layout(client.persist_directory, NAME)["passages_without_parent_hint"] == 2


def test_hints_of_another_collection_do_not_stand_in_for_missing_ones(client):
    passages(client, "ATT00003", 2)
    other = client.client.create_collection("another_index", embedding_function=None)
    passages(client, "OTHER001", 2, collection=other, parent_hint="")
    assert read_index_layout(client.persist_directory, NAME)["passages_without_parent_hint"] == 2


@pytest.mark.parametrize("sql", [cc._LIBRARY_IDS, cc._TRUNCATED_RECORDS, cc._HINTED_ARTICLES])
def test_the_layout_queries_start_at_the_article_records(client, sql):
    con = sqlite3.connect(f"{client.persist_directory}/chroma.sqlite3")
    try:
        plan = [row[3] for row in con.execute("EXPLAIN QUERY PLAN " + sql, (NAME,))]
    finally:
        con.close()
    metadata = next(n for n, step in enumerate(plan) if step.split()[1] == "m")
    embeddings = next(n for n, step in enumerate(plan) if step.split()[1] == "e")
    assert embeddings < metadata and plan[metadata].startswith("SEARCH"), plan
