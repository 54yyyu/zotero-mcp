"""``semantic_search.hnsw_ef_search`` sets ChromaDB's search width on both collections."""

import json
import sys

import pytest

if sys.version_info >= (3, 14):
    pytest.skip("chromadb is not usable on Python 3.14+ here", allow_module_level=True)
pytest.importorskip("chromadb")

from zotero_mcp import chroma_client as cc
from zotero_mcp.chroma_client import ChromaClient, create_chroma_client, release_chroma_clients


class Client(ChromaClient):
    def _create_embedding_function(self):
        return None


def open_index(tmp_path, ef_search=None):
    release_chroma_clients()  # as a new process would
    return Client(persist_directory=str(tmp_path / "chroma"), hnsw_ef_search=ef_search)


def stored(client):
    return [
        client.client.get_collection(collection.name).configuration_json["hnsw"]["ef_search"]
        for collection in (client.collection, client._passages())
    ]


def add(client):
    client.collection.upsert(ids=["AAAA0001"], embeddings=[[1.0, 0.0]], documents=["a"])
    client._passages().upsert(ids=["AAAA0001#0"], embeddings=[[1.0, 0.0]], documents=["b"])


def test_without_the_setting_chromadbs_default_stays(tmp_path):
    assert stored(open_index(tmp_path)) == [100, 100]


def test_a_new_index_gets_the_setting_on_both_collections(tmp_path):
    assert stored(open_index(tmp_path, 1500)) == [1500, 1500]


def test_an_existing_index_gets_it_and_keeps_its_records(tmp_path):
    add(open_index(tmp_path))

    client = open_index(tmp_path, 400)

    assert stored(client) == [400, 400]
    assert client.get_all_ids() == {"AAAA0001", "AAAA0001#0"}
    found = client._passages().query(query_embeddings=[[1.0, 0.0]], n_results=1)
    assert found["ids"] == [["AAAA0001#0"]]


def test_only_the_search_width_changes(tmp_path):
    client = open_index(tmp_path)
    client.client.delete_collection(client.collection_name)
    client.client.create_collection(
        client.collection_name, embedding_function=None,
        configuration={"hnsw": {"space": "cosine", "ef_construction": 200, "max_neighbors": 32}},
    )
    hnsw = open_index(tmp_path, 400).collection.configuration_json["hnsw"]
    assert (hnsw["space"], hnsw["ef_construction"], hnsw["max_neighbors"], hnsw["ef_search"]) == ("cosine", 200, 32, 400)


def test_removing_the_setting_leaves_the_stored_value(tmp_path):
    stored(open_index(tmp_path, 400))
    assert stored(open_index(tmp_path)) == [400, 400]


def test_a_rebuild_keeps_the_setting(tmp_path):
    client = open_index(tmp_path, 400)
    add(client)
    client.reset_collection()
    assert stored(client) == [400, 400]


def test_an_unchanged_value_is_not_written_again(tmp_path, monkeypatch):
    stored(open_index(tmp_path, 400))
    from chromadb.api.models.Collection import Collection

    def modify(self, **kwargs):
        raise AssertionError("wrote a value that is already stored")

    monkeypatch.setattr(Collection, "modify", modify)
    warnings = []
    monkeypatch.setattr(cc.logger, "warning", warnings.append)
    open_index(tmp_path, 400)._passages()
    assert warnings == []


@pytest.mark.parametrize("value, expected", [(1500, 1500), (None, None), (0, None), ("1500", None), (True, None)])
def test_the_setting_is_read_from_the_config(tmp_path, monkeypatch, value, expected):
    monkeypatch.setattr(cc, "ChromaClient", lambda **kwargs: kwargs)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"semantic_search": {"hnsw_ef_search": value}}))
    client = create_chroma_client(str(config), persist_directory=str(tmp_path / "chroma"))
    assert client["hnsw_ef_search"] == expected
