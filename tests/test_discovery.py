"""Tests for the discovery tools (zotero_find_related_papers, zotero_library_coverage).

Network calls to OpenAlex are stubbed by monkeypatching
``zotero_mcp.tools.discovery.requests.get``. The Zotero client is stubbed by
monkeypatching ``zotero_mcp.client.get_zotero_client``.
"""

import sqlite3
from unittest.mock import Mock

import pytest
from _search_corpus import GROUP_ID, GROUP_LIBRARY_ID, Item, build_sqlite
from conftest import DummyContext, FakeZotero

from zotero_mcp import library
from zotero_mcp.local_db import LocalZoteroReader
from zotero_mcp.tools import discovery

# --- Fake HTTP plumbing ----------------------------------------------------


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def json(self):
        return self._payload


def _work(work_id, title, year, doi, cited_by, authors=None, **extra):
    w = {
        "id": work_id,
        "title": title,
        "publication_year": year,
        "doi": f"https://doi.org/{doi}" if doi else None,
        "cited_by_count": cited_by,
        "authorships": [{"author": {"display_name": a}} for a in (authors or [])],
    }
    w.update(extra)
    return w


# --- Fake Zotero -----------------------------------------------------------


class FakeZoteroDiscovery(FakeZotero):
    """FakeZotero that supports add_parameters/items for membership checks and
    children() for coverage."""

    def __init__(self):
        super().__init__()
        self._params = {}
        self._by_doi = {}  # normalized DOI -> list of items returned by items()

    def add_parameters(self, **kwargs):
        self._params = kwargs

    def items(self, **kwargs):
        q = (kwargs.get("q") or self._params.get("q") or "").strip().lower()
        if q and q in self._by_doi:
            return self._by_doi[q]
        if q:
            return []
        return self._items


def _make_zot(monkeypatch):
    zot = FakeZoteroDiscovery()
    monkeypatch.setattr("zotero_mcp.client.get_zotero_client", lambda: zot)
    return zot


def _patch_requests(monkeypatch, handler):
    def fake_get(url, params=None, timeout=None, **kwargs):
        return handler(url, params or {})

    monkeypatch.setattr(discovery.requests, "get", fake_get)


# NOTE: DOIs below use the real `10.NNNN/...` shape because the tool normalizes
# DOIs via _helpers._normalize_doi, which (correctly) rejects malformed ones.


# --- find_related_papers: references --------------------------------------


def test_references_direction(monkeypatch):
    _make_zot(monkeypatch)

    source = {
        "id": "https://openalex.org/W1",
        "title": "Source Paper",
        "display_name": "Source Paper",
        "referenced_works": [
            "https://openalex.org/W10",
            "https://openalex.org/W11",
        ],
        "cited_by_api_url": "https://api.openalex.org/works?filter=cites:W1",
    }
    ref_results = {
        "results": [
            _work("https://openalex.org/W10", "Ref A", 2010, "10.1234/refa", 5, ["Alice A"]),
            _work("https://openalex.org/W11", "Ref B", 2012, "10.1234/refb", 9, ["Bob B"]),
        ]
    }

    def handler(url, params):
        if url.endswith("/works/https://doi.org/10.1234/x"):
            return FakeResponse(200, source)
        if url.endswith("/works") and "openalex_id" in params.get("filter", ""):
            return FakeResponse(200, ref_results)
        return FakeResponse(404, {})

    _patch_requests(monkeypatch, handler)

    out = discovery.find_related_papers("10.1234/x", direction="references", ctx=DummyContext())
    assert "References" in out
    assert "Ref A" in out
    assert "Ref B" in out
    # references keep referenced_works order: Ref A before Ref B
    assert out.index("Ref A") < out.index("Ref B")
    assert "Citations" not in out


# --- find_related_papers: citations + sorting -----------------------------


def test_citations_direction_sorted_by_citation_count(monkeypatch):
    _make_zot(monkeypatch)

    cited_url = "https://api.openalex.org/works?filter=cites:W1"
    source = {
        "id": "https://openalex.org/W1",
        "title": "Source Paper",
        "referenced_works": [],
        "cited_by_api_url": cited_url,
    }
    citing_results = {
        "results": [
            _work("https://openalex.org/W20", "Citer Low", 2020, "10.1234/low", 3, ["X"]),
            _work("https://openalex.org/W21", "Citer High", 2021, "10.1234/high", 99, ["Y"]),
        ]
    }

    def handler(url, params):
        if url.endswith("/works/https://doi.org/10.1234/x"):
            return FakeResponse(200, source)
        if url == cited_url:
            return FakeResponse(200, citing_results)
        return FakeResponse(404, {})

    _patch_requests(monkeypatch, handler)

    out = discovery.find_related_papers("10.1234/x", direction="citations", ctx=DummyContext())
    assert "Citations" in out
    assert "References" not in out
    # Higher citation count first
    assert out.index("Citer High") < out.index("Citer Low")


def test_citations_fall_back_to_cites_filter_without_api_url(monkeypatch):
    """OpenAlex no longer returns `cited_by_api_url`, so the citing works have to be
    looked up through the `cites:` filter built from the work's own id."""
    _make_zot(monkeypatch)

    source = {
        "id": "https://openalex.org/W1",
        "title": "Source Paper",
        "referenced_works": [],
    }
    citing_results = {
        "results": [
            _work("https://openalex.org/W20", "Citer Low", 2020, "10.1234/low", 3, ["X"]),
            _work("https://openalex.org/W21", "Citer High", 2021, "10.1234/high", 99, ["Y"]),
        ]
    }
    seen: list[tuple[str, dict]] = []

    def handler(url, params):
        if url.endswith("/works/https://doi.org/10.1234/x"):
            return FakeResponse(200, source)
        seen.append((url, params))
        if url.endswith("/works") and params.get("filter") == "cites:W1":
            return FakeResponse(200, citing_results)
        return FakeResponse(404, {})

    _patch_requests(monkeypatch, handler)

    out = discovery.find_related_papers("10.1234/x", direction="citations", ctx=DummyContext())
    assert seen, "no citations lookup was attempted"
    assert "2 citations" in out
    assert "Citer High" in out and "Citer Low" in out
    assert out.index("Citer High") < out.index("Citer Low")

    assert all(p.get("sort") == "cited_by_count:desc" for _u, p in seen)

    # Nothing to name the work with: no query is invented, and it is not reported as zero.
    seen.clear()
    source.pop("id")
    out = discovery.find_related_papers("10.1234/x", direction="citations", ctx=DummyContext())
    assert not seen
    assert "citations lookup FAILED" in out


def _refs_source(n):
    return {
        "id": "https://openalex.org/W1",
        "title": "Source Paper",
        "referenced_works": [f"https://openalex.org/W{100 + i}" for i in range(n)],
    }


def test_dead_references_are_backfilled_up_to_limit(monkeypatch):
    """A referenced work missing from OpenAlex must not shrink the answer (#458 item 3)."""
    _make_zot(monkeypatch)
    source = _refs_source(5)
    calls = []

    def handler(url, params):
        if url.endswith("/works/https://doi.org/10.1234/x"):
            return FakeResponse(200, source)
        ids = params["filter"].removeprefix("openalex_id:").split("|")
        calls.append(ids)
        live = [i for i in ids if i != "W101"]  # W101 is dead
        return FakeResponse(200, {"results": [
            _work(f"https://openalex.org/{i}", f"Ref {i}", 2010, f"10.1/{i}", 1, ["A"]) for i in live
        ]})

    _patch_requests(monkeypatch, handler)
    out = discovery.find_related_papers("10.1234/x", direction="references", limit=3,
                                        ctx=DummyContext())
    assert "Found 3 references" in out
    assert out.index("Ref W100") < out.index("Ref W102") < out.index("Ref W103")
    assert calls == [["W100", "W101", "W102"], ["W103", "W104"]]


def test_failed_lookups_are_not_reported_as_empty(monkeypatch):
    """A failed OpenAlex request must be distinguishable from zero results (#458 item 4)."""
    _make_zot(monkeypatch)
    source = _refs_source(2)

    def handler(url, params):
        if url.endswith("/works/https://doi.org/10.1234/x"):
            return FakeResponse(200, source)
        return FakeResponse(503, {})

    _patch_requests(monkeypatch, handler)
    out = discovery.find_related_papers("10.1234/x", direction="both", ctx=DummyContext())
    assert "0 references (INCOMPLETE: an OpenAlex lookup failed)" in out
    assert "citations lookup FAILED (this is not a zero)" in out


# --- find_related_papers: library membership flagging ---------------------


def test_library_membership_flagging(monkeypatch):
    zot = _make_zot(monkeypatch)
    # Mark 10.1234/refa as already in library.
    zot._by_doi["10.1234/refa"] = [{"key": "INLIB001", "data": {"itemType": "journalArticle", "DOI": "10.1234/refa"}}]

    source = {
        "id": "https://openalex.org/W1",
        "title": "Source Paper",
        "referenced_works": ["https://openalex.org/W10", "https://openalex.org/W11"],
        "cited_by_api_url": "https://api.openalex.org/works?filter=cites:W1",
    }
    ref_results = {
        "results": [
            _work("https://openalex.org/W10", "Ref A", 2010, "10.1234/refa", 5, ["Alice"]),
            _work("https://openalex.org/W11", "Ref B", 2012, "10.1234/refb", 9, ["Bob"]),
        ]
    }

    def handler(url, params):
        if url.endswith("/works/https://doi.org/10.1234/x"):
            return FakeResponse(200, source)
        if url.endswith("/works") and "openalex_id" in params.get("filter", ""):
            return FakeResponse(200, ref_results)
        return FakeResponse(404, {})

    _patch_requests(monkeypatch, handler)

    out = discovery.find_related_papers("10.1234/x", direction="references", ctx=DummyContext())
    assert "in library ✓" in out
    assert "not in library" in out
    assert "1 already in library" in out


def test_library_membership_matches_url_form_doi_stored_in_zotero(monkeypatch):
    """Zotero often stores the DOI as a doi.org URL, which is what the connector
    writes; the OpenAlex side is always normalised, so both sides must be."""
    zot = _make_zot(monkeypatch)
    zot._by_doi["10.1234/refa"] = [
        {"key": "URLDOI01", "data": {"itemType": "journalArticle", "DOI": "https://doi.org/10.1234/refa"}}
    ]

    source = {
        "id": "https://openalex.org/W1",
        "title": "Source Paper",
        "referenced_works": ["https://openalex.org/W10", "https://openalex.org/W11"],
        "cited_by_api_url": "https://api.openalex.org/works?filter=cites:W1",
    }
    ref_results = {
        "results": [
            _work("https://openalex.org/W10", "Ref A", 2010, "10.1234/refa", 5, ["Alice"]),
            _work("https://openalex.org/W11", "Ref B", 2012, "10.1234/refb", 9, ["Bob"]),
        ]
    }

    def handler(url, params):
        if url.endswith("/works/https://doi.org/10.1234/x"):
            return FakeResponse(200, source)
        if url.endswith("/works") and "openalex_id" in params.get("filter", ""):
            return FakeResponse(200, ref_results)
        return FakeResponse(404, {})

    _patch_requests(monkeypatch, handler)

    out = discovery.find_related_papers("10.1234/x", direction="references", ctx=DummyContext())
    assert "1 already in library" in out


@pytest.mark.parametrize("stored, distractions", [
    ("10.1234/refa", 0),  # DOI field only
    ("10.1234/refa", 5),  # sixth quick-search hit
    ("https://doi.org/10.1234%2FRefA", 0),
])
def test_related_sqlite_checks_active_library_doi_field(tmp_path, monkeypatch, stored, distractions):
    """Quick search misses DOI-only items and can rank abstract mentions first (#966)."""
    db = tmp_path / "zotero.sqlite"
    group = GROUP_LIBRARY_ID
    build_sqlite(db, [
        Item("TARGET01", library_id=group, doi=stored,
             abstract="10.1234/refa" if distractions else None),
        Item("PERSONAL", doi="10.1234/refb"),
        Item("DELETED1", library_id=group, doi="10.1234/refb"),
        Item("ATTACH01", item_type="attachment", library_id=group, doi="10.1234/refb"),
        Item("PREFIX01", library_id=group, doi="10.1234/refb2", abstract="10.1234/refb"),
        *(Item(f"NOISE00{i}", library_id=group, doi=f"10.1234/other{i}",
               abstract="10.1234/refa", date_modified="2025-01-01 00:00:00")
          for i in range(distractions)),
    ])
    source = {"referenced_works": ["W10", "W11"]}
    refs = {"results": [
        _work("W10", "Ref A", 2010, "10.1234/refa", 5),
        _work("W11", "Ref B", 2012, "10.1234/refb", 9),
    ]}
    _patch_requests(monkeypatch, lambda url, params: FakeResponse(
        200, refs if url.endswith("/works") else source,
    ))
    with LocalZoteroReader(str(db)) as reader:
        backend = library.FallbackBackend(
            library.SqliteBackend(reader, GROUP_ID), lambda: pytest.fail("unexpected API call")
        )
        monkeypatch.setattr(library, "get_library_backend", lambda: backend)
        out = discovery.find_related_papers("10.1234/x", direction="references", ctx=DummyContext())

    assert "1 already in library" in out
    first, second = out.split("**Ref B**")
    assert "in library ✓" in first
    assert "not in library" in second


@pytest.mark.parametrize("read_fails", [False, True])
def test_sqlite_checks_both_directions_in_one_batch(monkeypatch, read_fails):
    reader = Mock(spec=LocalZoteroReader)
    reader.matching_dois.return_value = {"10.1234/b"}
    if read_fails:
        reader.matching_dois.side_effect = sqlite3.OperationalError("read failed")
    backend = library.SqliteBackend(reader, 0)
    monkeypatch.setattr(library, "get_library_backend", lambda: backend)
    responses = [
        _refs_source(1),
        {"results": [_work("W100", "Reference", 2010, "10.1234/a", 1)]},
        {"results": [_work("W200", "Citation", 2025, "10.1234/B", 2)]},
    ]
    monkeypatch.setattr(discovery, "_openalex_get", Mock(side_effect=responses))

    out = discovery.find_related_papers("10.1234/x", direction="both", ctx=DummyContext())

    reader.matching_dois.assert_called_once_with({"10.1234/a", "10.1234/b"}, group_id=0)
    assert "**Reference**" in out and "**Citation**" in out
    if read_fails:
        assert "library lookup failed" in out
        assert out.count("library status unknown") == 2
        assert "not in library" not in out and "0 already in library" not in out
    else:
        assert "1 already in library" in out
        assert "in library ✓" in out.split("**Citation**")[1]


# --- find_related_papers: no DOI error path -------------------------------


def test_no_doi_error_path(monkeypatch):
    _make_zot(monkeypatch)
    # requests.get should never be called, but stub it to a clear failure.
    _patch_requests(monkeypatch, lambda url, params: FakeResponse(404, {}))

    out = discovery.find_related_papers("not a doi at all", ctx=DummyContext())
    assert "Could not resolve a DOI" in out


def test_item_key_without_doi(monkeypatch):
    zot = _make_zot(monkeypatch)
    zot._items = [{"key": "ABCD1234", "data": {"itemType": "journalArticle"}}]
    _patch_requests(monkeypatch, lambda url, params: FakeResponse(404, {}))

    out = discovery.find_related_papers("ABCD1234", ctx=DummyContext())
    assert "Could not resolve a DOI" in out


def test_item_key_with_doi_resolves(monkeypatch):
    zot = _make_zot(monkeypatch)
    zot._items = [{"key": "ABCD1234", "data": {"itemType": "journalArticle", "DOI": "10.1234/x"}}]
    source = {
        "id": "https://openalex.org/W1",
        "title": "Source Paper",
        "referenced_works": [],
        "cited_by_api_url": "https://api.openalex.org/works?filter=cites:W1",
    }

    def handler(url, params):
        if url.endswith("/works/https://doi.org/10.1234/x"):
            return FakeResponse(200, source)
        return FakeResponse(200, {"results": []})

    _patch_requests(monkeypatch, handler)

    out = discovery.find_related_papers("ABCD1234", direction="both", ctx=DummyContext())
    assert "Related Papers for: Source Paper" in out


# --- library_coverage -----------------------------------------------------


class FakeZoteroCoverage(FakeZoteroDiscovery):
    def collection_items(self, key, start=0, limit=100, **kwargs):
        return self._items[start : start + limit]

    def collection(self, key, **kwargs):
        # Real pyzotero has this; the coverage scan now confirms a
        # collection exists before listing it, so the fake needs it too.
        return {"key": key, "data": {"name": f"Collection {key}"}}

    def items(self, start=None, limit=None, **kwargs):
        if start is not None:
            return self._items[start : start + (limit or 100)]
        return super().items(**kwargs)


def _make_coverage_zot(monkeypatch):
    zot = FakeZoteroCoverage()
    monkeypatch.setattr("zotero_mcp.client.get_zotero_client", lambda: zot)
    return zot


def test_library_coverage_missing_and_present(monkeypatch):
    zot = _make_coverage_zot(monkeypatch)
    zot._items = [
        {
            "key": "PAP1",
            "data": {"itemType": "journalArticle", "title": "Has PDF", "date": "2021", "DOI": "10.1234/haspdf"},
        },
        {
            "key": "PAP2",
            "data": {"itemType": "journalArticle", "title": "No PDF", "date": "2022", "DOI": "10.1234/nopdf"},
        },
    ]
    zot._children = {
        "PAP1": [{"key": "ATT1", "data": {"itemType": "attachment", "contentType": "application/pdf"}}],
        "PAP2": [{"key": "NOTE1", "data": {"itemType": "note"}}],
    }

    out = discovery.library_coverage(ctx=DummyContext())
    assert "Items scanned: 2" in out
    assert "With PDF: 1" in out
    assert "Missing PDF: 1" in out
    assert "Coverage: 50.0%" in out
    assert "No PDF" in out
    assert "10.1234/nopdf" in out
    # Item that has a PDF should not appear in the missing list.
    assert "Has PDF" not in out.split("Items Missing")[1] if "Items Missing" in out else True


def test_library_coverage_standalone_pdf_counts(monkeypatch):
    zot = _make_coverage_zot(monkeypatch)
    zot._items = [
        {
            "key": "STAND1",
            "data": {"itemType": "attachment", "contentType": "application/pdf", "filename": "loose.pdf"},
        },
    ]
    out = discovery.library_coverage(ctx=DummyContext())
    assert "Items scanned: 1" in out
    assert "With PDF: 1" in out
    assert "Coverage: 100.0%" in out


def test_library_coverage_scoped_collection(monkeypatch):
    zot = _make_coverage_zot(monkeypatch)
    zot._items = [
        {
            "key": "PAP2",
            "data": {"itemType": "journalArticle", "title": "No PDF", "date": "2022", "DOI": "10.1234/nopdf"},
        },
    ]
    zot._children = {"PAP2": []}
    out = discovery.library_coverage(collection_key="ABCD1234", ctx=DummyContext())
    assert "collection ABCD1234" in out
    assert "Missing PDF: 1" in out


def test_library_coverage_children_error_tolerated(monkeypatch):
    zot = _make_coverage_zot(monkeypatch)
    zot._items = [
        {"key": "PAP3", "data": {"itemType": "journalArticle", "title": "Boom", "date": "2020"}},
    ]

    def boom(key, **kwargs):
        raise RuntimeError("network down")

    zot.children = boom
    out = discovery.library_coverage(ctx=DummyContext())
    # Treated as missing, not an error.
    assert "Missing PDF: 1" in out
    assert "Boom" in out
