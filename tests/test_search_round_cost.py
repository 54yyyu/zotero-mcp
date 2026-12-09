"""A search costs one Chroma query and one Zotero round in the common case.

A paper's own record and its file's record collapse into one result, so a
first fetch of exactly ``limit`` records comes back short and asks again. The
first fetch is sized for that collapse. Web-mode hits on an attachment's
record guess their parent from ``parent_hint`` in the same batch.

Fakes only; HOME and Path.home point into tmp_path.
"""

import sys

import pytest

if sys.version_info >= (3, 14):
    pytest.skip(
        "chromadb relies on pydantic v1 paths incompatible with Python 3.14+",
        allow_module_level=True,
    )

from test_semantic_owner_resolution import (  # noqa: E402
    _attachment,
    _hit,
    _isolated,  # noqa: F401  (autouse fixture)
    _keys,
    _regular,
    _search,
)


def _papers_with_files(n):
    hits, items = [], []
    for i in range(n):
        paper, att = f"PAP{i:05d}", f"ATT{i:05d}"
        hits.append(_hit(paper, "the abstract", item_key=paper))
        hits.append(_hit(f"{att}#0", "the file text", item_key=att, parent_hint=paper, chunk_index=0, n_chunks=1))
        items += [_regular(paper), _attachment(att, paper)]
    return hits, items


@pytest.mark.parametrize("chunking", [False, True])
def test_an_unfiltered_search_with_collapsing_records_is_one_round(monkeypatch, tmp_path, chunking):
    hits, items = _papers_with_files(40)
    s, zot = _search(monkeypatch, tmp_path, hits, items, chunking=chunking)

    out = s.search("mindfulness", limit=10)

    assert _keys(out) == [f"PAP{i:05d}" for i in range(10)]
    assert len(s.chroma_client.calls) == 1
    assert len(zot.batch_calls) == 1


def test_chunked_hits_name_their_parent_in_the_first_batch(monkeypatch, tmp_path):
    hits = [_hit(f"ATT{i}#0", "text", item_key=f"ATT{i}", parent_hint=f"PAP{i}", chunk_index=0, n_chunks=1)
            for i in range(5)]
    items = [x for i in range(5) for x in (_regular(f"PAP{i}"), _attachment(f"ATT{i}", f"PAP{i}"))]
    s, zot = _search(monkeypatch, tmp_path, hits, items)

    out = s.search("q", limit=5)

    assert _keys(out) == [f"PAP{i}" for i in range(5)]
    assert len(zot.batch_calls) == 1


def test_a_wrong_hint_still_resolves_with_a_second_call(monkeypatch, tmp_path):
    hits = [
        _hit("ATT1#0", "text", item_key="ATT1", parent_hint="PAP1", chunk_index=0, n_chunks=1),
        _hit("ATT2#0", "text", item_key="ATT2", parent_hint="WRONG", chunk_index=0, n_chunks=1),
        _hit("ATT3#0", "text", item_key="ATT3", chunk_index=0, n_chunks=1),
    ]
    items = [_regular("PAP1"), _regular("PAP2"), _regular("PAP3"),
             _attachment("ATT1", "PAP1"), _attachment("ATT2", "PAP2"), _attachment("ATT3", "PAP3")]
    s, zot = _search(monkeypatch, tmp_path, hits, items)

    out = s.search("q", limit=5)

    assert _keys(out) == ["PAP1", "PAP2", "PAP3"]
    assert len(zot.batch_calls) == 2
    assert set(zot.batch_calls[1]) == {"PAP2", "PAP3"}


# --- lookups stop once `limit` owners are found (0.17.3 made one request) ---

def _papers_with_two_files(n):
    hits, items = [], []
    for i in range(n):
        paper = f"PAP{i:05d}"
        hits.append(_hit(paper, "the abstract", item_key=paper))
        items.append(_regular(paper))
        for side in "AB":
            att = f"AT{side}{i:05d}"
            hits.append(_hit(att, "the file text", item_key=att, parent_hint=paper))
            items.append(_attachment(att, paper))
    return hits, items


def _papers_with_passages(n, per=5, trashed=(), titles=None):
    hits, items = [], []
    for i in range(n):
        paper, att = f"PAP{i:05d}", f"ATT{i:05d}"
        for k in range(per):
            hits.append(_hit(f"{att}#{k}", "text", item_key=att, parent_hint=paper, chunk_index=k, n_chunks=per))
        title = titles(i) if titles else "A Paper"
        items += [_regular(paper, title=title, deleted=i in trashed), _attachment(att, paper)]
    return hits, items


def _asked(zot):
    return {key for batch in zot.batch_calls for key in batch}


@pytest.mark.parametrize("chunking", [False, True])
@pytest.mark.parametrize("limit", [10, 25])
def test_a_paper_and_its_file_cost_one_query_and_one_request(monkeypatch, tmp_path, chunking, limit):
    hits, items = _papers_with_files(200)
    s, zot = _search(monkeypatch, tmp_path, hits, items, chunking=chunking)

    out = s.search("q", limit=limit)

    assert _keys(out) == [f"PAP{i:05d}" for i in range(limit)]
    assert len(s.chroma_client.calls) == 1
    assert len(zot.batch_calls) == 1


@pytest.mark.parametrize("limit", [10, 25])
def test_items_with_two_files_stop_asking_once_limit_owners_are_found(monkeypatch, tmp_path, limit):
    hits, items = _papers_with_two_files(200)
    s, zot = _search(monkeypatch, tmp_path, hits, items, chunking=False)

    out = s.search("q", limit=limit)

    assert _keys(out) == [f"PAP{i:05d}" for i in range(limit)]
    # Two files a paper leave the first fetch short, so Chroma is asked again,
    # but only the keys up to the limit-th paper are looked up.
    assert [c["n_results"] for c in s.chroma_client.calls] == [limit * 2, limit * 8]
    assert len(zot.batch_calls) == 2
    assert f"PAP{limit + 17:05d}" not in _asked(zot)


@pytest.mark.parametrize("limit", [10, 25])
def test_passage_heavy_chunked_search_stops_asking_once_limit_owners_are_found(monkeypatch, tmp_path, limit):
    hits, items = _papers_with_passages(200)
    s, zot = _search(monkeypatch, tmp_path, hits, items, chunking=True)

    out = s.search("q", limit=limit)

    assert _keys(out) == [f"PAP{i:05d}" for i in range(limit)]
    assert [c["n_results"] for c in s.chroma_client.calls] == [limit * 4, limit * 16]
    assert len(zot.batch_calls) == 2
    assert len(_asked(zot)) <= 2 * limit + 50


def test_stopping_early_keeps_rank_order_trash_and_filters(monkeypatch, tmp_path):
    trashed = {i for i in range(200) if i % 3 == 0}
    hits, items = _papers_with_passages(200, trashed=trashed, titles=lambda i: "Keep" if i % 2 else "Drop")
    s, zot = _search(monkeypatch, tmp_path, hits, items, chunking=True)

    out = s.search("q", limit=10, filters={"title": "Keep"})

    expected = [f"PAP{i:05d}" for i in range(200) if i % 2 and i not in trashed][:10]
    assert _keys(out) == expected
    assert f"PAP{199:05d}" not in _asked(zot)
