"""A re-ranked passage search caps passages per paper at two so one long book
cannot consume the re-rank budget and crowd other papers out of the results.

Fakes only; HOME and Path.home point into tmp_path.
"""

import collections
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

from zotero_mcp.semantic_search import RERANK_MAX_PASSAGES_PER_ITEM, APIReranker  # noqa: E402


class _FakeReranker(APIReranker):
    """Records every batch of documents sent to rerank_detailed."""

    def __init__(self):
        self.batches: list[list[str]] = []

    def rerank_detailed(self, query, documents, top_k=None):
        self.batches.append(list(documents))
        # Score deterministically in descending order of input index so ties stay predictable.
        pairs = [(i, 1.0 - i * 0.001) for i in range(len(documents))]
        return pairs, None


def _crowded_book_fixture(book_passages=200, other_papers=10, other_passages=4):
    hits, items = [], []
    # 1 book dominating the top of the embedding ranking
    book_key, book_att = "BOOK0001", "BATT0001"
    items += [_regular(book_key, title="Long Book"), _attachment(book_att, book_key)]
    for k in range(book_passages):
        hits.append(
            _hit(
                f"{book_att}#{k}",
                f"{book_key} passage {k}",
                item_key=book_att,
                parent_hint=book_key,
                chunk_index=k,
                n_chunks=book_passages,
            )
        )
    # Followed by distinct papers
    for p in range(other_papers):
        pkey, patt = f"PAP{p:05d}", f"ATT{p:05d}"
        items += [_regular(pkey, title=f"Paper {p}"), _attachment(patt, pkey)]
        for k in range(other_passages):
            hits.append(
                _hit(
                    f"{patt}#{k}",
                    f"{pkey} passage {k}",
                    item_key=patt,
                    parent_hint=pkey,
                    chunk_index=k,
                    n_chunks=other_passages,
                )
            )
    return hits, items


def test_reranked_search_returns_limit_papers_when_one_book_dominates(monkeypatch, tmp_path):
    hits, items = _crowded_book_fixture(book_passages=200, other_papers=10, other_passages=4)
    s, _ = _search(monkeypatch, tmp_path, hits, items, chunking=True)
    reranker = _FakeReranker()
    s._get_reranker = lambda: reranker
    s._reranker_config = {"candidate_multiplier": 5}

    out = s.search("alpha function", limit=5)

    assert len(_keys(out)) == 5
    assert _keys(out)[0] == "BOOK0001"
    # Across all rounds, at most RERANK_MAX_PASSAGES_PER_ITEM passages of BOOK0001 were sent to the reranker.
    sent_docs = [doc for batch in reranker.batches for doc in batch]
    per_paper = collections.Counter(doc.split()[0] for doc in sent_docs)
    assert all(count <= RERANK_MAX_PASSAGES_PER_ITEM for count in per_paper.values())
    assert per_paper["BOOK0001"] == RERANK_MAX_PASSAGES_PER_ITEM


def test_round_one_caps_passages_per_item_before_reranking(monkeypatch, tmp_path):
    hits, items = _crowded_book_fixture(book_passages=23, other_papers=1, other_passages=2)
    s, _ = _search(monkeypatch, tmp_path, hits, items, chunking=True)
    reranker = _FakeReranker()
    s._get_reranker = lambda: reranker
    s._reranker_config = {"candidate_multiplier": 5}

    out = s.search("alpha function", limit=5)

    assert _keys(out) == ["BOOK0001", "PAP00000"]
    # Round 1 fetched 25 hits (23 BOOK0001 + 2 PAP00000), capped to 2 + 2 = 4 docs.
    assert len(reranker.batches) == 1
    assert len(reranker.batches[0]) == 4


def test_post_filtered_reranked_search_caps_per_owner(monkeypatch, tmp_path):
    hits, items = _crowded_book_fixture(book_passages=40, other_papers=8, other_passages=4)
    s, _ = _search(monkeypatch, tmp_path, hits, items, chunking=True)
    reranker = _FakeReranker()
    s._get_reranker = lambda: reranker
    s._reranker_config = {"candidate_multiplier": 5}

    out = s.search("alpha function", limit=5, filters={"item_type": "journalArticle"})

    assert len(_keys(out)) == 5
    sent_docs = [doc for batch in reranker.batches for doc in batch]
    per_paper = collections.Counter(doc.split()[0] for doc in sent_docs)
    assert all(count <= RERANK_MAX_PASSAGES_PER_ITEM for count in per_paper.values())
