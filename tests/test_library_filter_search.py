"""A search limited to one library does not hand ChromaDB a filter that matches most of the index."""

import importlib.util
import sys

import pytest

if sys.version_info >= (3, 14):
    pytest.skip("chromadb is not compatible with Python 3.14+", allow_module_level=True)
if importlib.util.find_spec("chromadb") is None:
    pytest.skip("chromadb is not installed", allow_module_level=True)

import chromadb

from zotero_mcp.chroma_client import _query_in_library, _split_library

PERSONAL, GROUP = 0, 42


class Recorder:
    """A real collection that notes each query's ``n_results`` and ``where``."""

    def __init__(self, collection):
        self.collection = collection
        self.queries = []

    def query(self, **kwargs):
        self.queries.append((kwargs["n_results"], kwargs["where"]))
        return self.collection.query(**kwargs)

    def __getattr__(self, name):
        return getattr(self.collection, name)


def _collection(tmp_path, libraries):
    """One record per entry of ``libraries``, each a little further from the query at 0 than the one before."""
    collection = chromadb.PersistentClient(str(tmp_path / "chroma")).create_collection(
        "passages", embedding_function=None
    )
    collection.add(
        ids=[f"K{i:07d}#0" for i in range(len(libraries))],
        embeddings=[[float(i), 1.0] for i in range(len(libraries))],
        documents=[f"text {i}" for i in range(len(libraries))],
        metadatas=[
            {"item_key": f"K{i:07d}"} | ({} if library is None else {"group_id": library})
            for i, library in enumerate(libraries)
        ],
    )
    return Recorder(collection)


def _search(collection, where, n_results=5, queries=((0.0, 1.0),)):
    return _query_in_library(
        collection, n_results=n_results, where=where, where_document=None, query_embeddings=[list(q) for q in queries]
    )


def _same_as_filtered(collection, where, found, n_results=5, queries=((0.0, 1.0),)):
    filtered = collection.collection.query(
        n_results=n_results, where=where, query_embeddings=[list(q) for q in queries]
    )
    return all(found[field] == filtered[field] for field in ("ids", "distances", "documents", "metadatas"))


def test_the_only_library_is_searched_without_a_filter(tmp_path):
    collection = _collection(tmp_path, [PERSONAL] * 30)
    found = _search(collection, {"group_id": PERSONAL})

    assert collection.queries == [(5, None)]
    assert _same_as_filtered(collection, {"group_id": PERSONAL}, found)


def test_hits_of_other_libraries_and_of_none_are_dropped(tmp_path):
    collection = _collection(tmp_path, [GROUP, PERSONAL, None, PERSONAL] * 20)
    found = _search(collection, {"group_id": PERSONAL})

    assert collection.queries == [(5, None), (50, None)]
    assert _same_as_filtered(collection, {"group_id": PERSONAL}, found)


def test_a_library_too_far_from_the_query_is_found_with_the_filter(tmp_path):
    collection = _collection(tmp_path, [PERSONAL] * 100 + [GROUP] * 8)
    found = _search(collection, {"group_id": GROUP})

    assert collection.queries == [(5, None), (50, None), (5, {"group_id": GROUP})]
    assert found["ids"] == [[f"K{i:07d}#0" for i in range(100, 105)]]


def test_other_conditions_stay_in_the_filter(tmp_path):
    collection = _collection(tmp_path, [PERSONAL, PERSONAL, GROUP] * 20)
    named = [{"item_key": {"$in": [f"K{i:07d}" for i in range(4, 40)]}}, {"item_key": {"$ne": "K0000007"}}]
    where = {"$and": [{"group_id": PERSONAL}, *named]}
    found = _search(collection, where)

    assert collection.queries[0] == (5, {"$and": named})
    assert _same_as_filtered(collection, where, found)


def test_few_matches_of_the_other_conditions_need_no_library_filter(tmp_path):
    collection = _collection(tmp_path, [PERSONAL] * 60 + [GROUP])
    where = {"$and": [{"group_id": PERSONAL}, {"item_key": {"$in": ["K0000003", "K0000060"]}}]}
    found = _search(collection, where)

    assert collection.queries == [(5, {"item_key": {"$in": ["K0000003", "K0000060"]}})]
    assert found["ids"] == [["K0000003#0"]]


@pytest.mark.parametrize("extra", [None, {"item_key": {"$in": [f"K{i:07d}" for i in range(0, 40, 2)]}}])
def test_an_answer_that_is_short_for_no_reason_is_not_taken_for_all_there_is(tmp_path, extra):
    collection = _collection(tmp_path, [PERSONAL] * 40)
    where = {"$and": [{"group_id": PERSONAL}, extra]} if extra else {"group_id": PERSONAL}
    query = collection.query

    def short(**kwargs):
        return query(**{**kwargs, "n_results": 2} if kwargs["where"] == extra else kwargs)

    collection.query = short
    found = _search(collection, where)

    assert len(found["ids"][0]) == 5
    assert _same_as_filtered(collection, where, found)


def test_each_of_several_queries_gets_its_own_results(tmp_path):
    collection = _collection(tmp_path, [PERSONAL, GROUP] * 40)
    queries = ((0.0, 1.0), (60.3, 1.0))
    found = _search(collection, {"group_id": GROUP}, queries=queries)

    assert _same_as_filtered(collection, {"group_id": GROUP}, found, queries=queries)


@pytest.mark.parametrize(
    "where",
    [
        None,
        {"item_key": "K"},
        {"group_id": False},
        {"group_id": {"$ne": 0}},
        {"$or": [{"group_id": 0}, {"group_id": 42}]},
        {"$and": [{"group_id": 42}, {"chunk_index": {"$gte": 0}}]},
        {"$and": [{"group_id": 42}, {"$or": [{"item_key": "K"}, {"has_fulltext": True}]}]},
    ],
)
def test_other_filters_are_left_alone(where):
    assert _split_library(where) == (None, where)
