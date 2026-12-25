"""Tests for the synthesis tool module (digest + bibliography export)."""

import json

import pytest
from conftest import DummyContext, FakeZotero

import zotero_mcp.client as zotero_client
from zotero_mcp.tools import synthesis

# ---------------------------------------------------------------------------
# synthesize_annotations
# ---------------------------------------------------------------------------


class _DigestZotero(FakeZotero):
    """FakeZotero returning annotation/note fixtures and resolvable parents."""

    def __init__(self):
        super().__init__()
        # parent metadata items (papers) and the attachment between them.
        self._title_map = {
            "PAPER001": "Attention Is All You Need",
            "PAPER002": "Deep Residual Learning",
            "ATTACH01": {"itemType": "attachment", "parentItem": "PAPER001", "title": "Full Text PDF"},
            "ATTACH02": {"itemType": "attachment", "parentItem": "PAPER002", "title": "Full Text PDF"},
        }

    def item(self, item_key):
        entry = self._title_map.get(item_key)
        if isinstance(entry, dict):
            return {"key": item_key, "data": entry}
        if isinstance(entry, str):
            return {"key": item_key, "data": {"itemType": "journalArticle", "title": entry}}
        return {"key": item_key, "data": {"title": f"Item {item_key}"}}

    def items(self, **kwargs):
        item_type = kwargs.get("itemType")
        if item_type == "annotation":
            return [
                {
                    "key": "ANN1",
                    "data": {
                        "itemType": "annotation",
                        "annotationText": "Self-attention scales to long sequences",
                        "annotationComment": "key claim",
                        "parentItem": "ATTACH01",
                    },
                },
                {
                    "key": "ANN2",
                    "data": {
                        "itemType": "annotation",
                        "annotationText": "Residual connections ease optimization",
                        "annotationComment": "",
                        "parentItem": "ATTACH02",
                    },
                },
            ]
        if item_type == "note":
            return [
                {
                    "key": "NOTE1",
                    "data": {
                        "itemType": "note",
                        "note": "<p>Transformers remove recurrence entirely.</p>",
                        "parentItem": "PAPER001",
                    },
                },
            ]
        return []


def test_synthesize_annotations_groups_by_paper(monkeypatch):
    fake = _DigestZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.synthesize_annotations(ctx=DummyContext())

    # Grouped under resolved paper titles, not raw keys.
    assert "## Attention Is All You Need" in out
    assert "## Deep Residual Learning" in out
    # Highlight text surfaced.
    assert "Self-attention scales to long sequences" in out
    assert "Residual connections ease optimization" in out
    # Comment surfaced for the first annotation.
    assert "key claim" in out
    # Note excerpt (HTML stripped) surfaced under its paper.
    assert "Transformers remove recurrence entirely." in out
    # Summary line counts.
    assert "2 papers" in out
    assert "2 highlights" in out
    assert "1 notes" in out


def test_synthesize_annotations_markdown_disambiguates_same_title(monkeypatch):
    """Two distinct papers sharing a title get distinguishable headings."""
    fake = _DigestZotero()
    fake._title_map["PAPER002"] = "Attention Is All You Need"
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.synthesize_annotations(ctx=DummyContext())

    assert "## Attention Is All You Need (PAPER001)" in out
    assert "## Attention Is All You Need (PAPER002)" in out
    # Still two papers, and each keeps its own highlight.
    assert "2 papers" in out
    assert "Self-attention scales to long sequences" in out
    assert "Residual connections ease optimization" in out


def test_synthesize_annotations_json_groups_structured_records_by_paper(monkeypatch):
    fake = _DigestZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    payload = json.loads(
        synthesis.synthesize_annotations(format="json", ctx=DummyContext())
    )

    assert payload["summary"] == {
        "papers": 2,
        "highlights": 2,
        "notes": 1,
    }
    papers = {paper["item_key"]: paper for paper in payload["papers"]}
    assert papers["PAPER001"]["title"] == "Attention Is All You Need"
    assert papers["PAPER001"]["highlights"][0] == {
        "annotation_key": "ANN1",
        "item_key": "PAPER001",
        "attachment_key": "ATTACH01",
        "parent_title": "Attention Is All You Need",
        "attachment_title": "Full Text PDF",
        "type": None,
        "page": None,
        "page_index": None,
        "text": "Self-attention scales to long sequences",
        "comment": "key claim",
        "color": None,
        "color_category": None,
        "tags": [],
        "created": None,
        "modified": None,
        "source": "zotero",
    }
    assert papers["PAPER001"]["notes"] == [{
        "note_key": "NOTE1",
        "item_key": "PAPER001",
        "parent_title": "Attention Is All You Need",
        "text": "Transformers remove recurrence entirely.",
        "tags": [],
        "created": None,
        "modified": None,
    }]


def test_synthesize_annotations_empty(monkeypatch):
    fake = FakeZotero()  # items() returns [] for every itemType
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.synthesize_annotations(ctx=DummyContext())
    assert "No annotations or notes found" in out


def test_synthesize_annotations_json_empty_result_is_structured(monkeypatch):
    fake = FakeZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    payload = json.loads(
        synthesis.synthesize_annotations(format="json", ctx=DummyContext())
    )

    assert payload == {
        "summary": {"papers": 0, "highlights": 0, "notes": 0},
        "papers": [],
    }


def test_synthesize_annotations_collection_scope_covers_standalone_items(monkeypatch):
    """A standalone PDF in the collection counts; a standalone note outside it does not."""

    class _Scoped(_DigestZotero):
        def collection(self, key):
            return {"key": key, "data": {}}

        def collection_items(self, key, **kwargs):
            return [
                {"key": "ATTACH09", "data": {"itemType": "attachment"}},
                {"key": "NOTE_IN", "data": {"itemType": "note"}},
            ]

        def items(self, **kwargs):
            if kwargs.get("itemType") == "annotation":
                return [{"key": "ANN9", "data": {"annotationText": "from the loose PDF", "parentItem": "ATTACH09"}}]
            if kwargs.get("itemType") == "note":
                return [
                    {"key": "NOTE_IN", "data": {"note": "<p>filed here</p>"}},
                    {"key": "NOTE_OUT", "data": {"note": "<p>filed elsewhere</p>"}},
                ]
            return []

    fake = _Scoped()
    fake._title_map["ATTACH09"] = {"itemType": "attachment", "title": "Loose.pdf"}
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)
    fetched, item = [], fake.item
    fake.item = lambda key: fetched.append(key) or item(key)

    out = synthesis.synthesize_annotations(collection_key="COLL1234", ctx=DummyContext())

    assert "NOTE_OUT" not in fetched
    assert "from the loose PDF" in out
    assert "filed here" in out
    assert "filed elsewhere" not in out


# ---------------------------------------------------------------------------
# export_bibliography
# ---------------------------------------------------------------------------


class _BibZotero(FakeZotero):
    """Stub matching what Zotero's API actually returns for rendering.

    Both the local and web APIs answer ``include=bib``/``citation`` with JSON
    rows carrying the rendered string, and ``format=bibtex`` with the whole
    .bib file as raw bytes. Neither serves ``content=`` (that implies Atom, and
    the local API 501s on it), so this stub raises if it ever sees one —
    sending ``content=`` is precisely the bug behind #371.
    """

    def __init__(self):
        super().__init__()
        self.last_kwargs = None

    def _render(self, kwargs):
        if kwargs.get("content"):
            raise AssertionError(
                "content= implies Atom, which the local API rejects (#371)"
            )
        if kwargs.get("format") == "bibtex":
            return b"@article{smith2020, title={Title}, author={Smith, J.}}"
        include = kwargs.get("include")
        if include == "citation":
            return [{"key": "ABCD1234", "citation": '<span>(Smith, 2020)</span>'}]
        if include == "bib":
            return [
                {
                    "key": "ABCD1234",
                    "bib": '<div class="csl-entry">Smith, J. (2020). Title. Journal.</div>',
                },
                # An attachment: present in the library, nothing to render.
                {"key": "ATTACH01", "bib": ""},
            ]
        return None

    def items(self, **kwargs):
        self.last_kwargs = kwargs
        rendered = self._render(kwargs)
        return self._items if rendered is None else rendered

    def top(self, **kwargs):
        self.last_kwargs = kwargs
        rendered = self._render(kwargs)
        return self._items if rendered is None else rendered

    def collection_items(self, key, **kwargs):
        self.last_kwargs = kwargs
        rendered = self._render(kwargs)
        if rendered is None:
            return super().collection_items(key, **kwargs)
        return rendered

    def collection_items_top(self, key, **kwargs):
        return self.collection_items(key, **kwargs)


def test_export_bibliography_bib_strips_html(monkeypatch):
    fake = _BibZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.export_bibliography(item_keys=["ABCD1234"], ctx=DummyContext())

    assert "Smith, J. (2020). Title. Journal." in out
    # HTML wrapper stripped.
    assert "csl-entry" not in out
    assert "Bibliography" in out
    # style passed through to the API.
    assert fake.last_kwargs.get("style") == "apa"
    assert fake.last_kwargs.get("include") == "bib"
    # Rows with nothing rendered (the attachment) are dropped, not emitted
    # as blank numbered entries.
    assert "\n2. " not in out


def test_export_bibliography_style_passthrough(monkeypatch):
    fake = _BibZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.export_bibliography(
        item_keys=["ABCD1234"],
        style="ieee",
        export_format="citation",
        ctx=DummyContext(),
    )

    assert fake.last_kwargs.get("style") == "ieee"
    assert fake.last_kwargs.get("include") == "citation"
    assert "(Smith, 2020)" in out
    assert "ieee" in out


def test_export_bibliography_bibtex_fenced(monkeypatch):
    fake = _BibZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.export_bibliography(
        item_keys=["ABCD1234"],
        export_format="bibtex",
        ctx=DummyContext(),
    )

    assert "@article{smith2020" in out
    assert "```bibtex" in out
    # bibtex is a whole-file export: format=, not include=, and style is
    # meaningless so it is not sent.
    assert fake.last_kwargs.get("format") == "bibtex"
    assert "style" not in fake.last_kwargs


def test_export_bibliography_bibtex_from_pyzotero_return_type(monkeypatch):
    """The real client does not return the raw bytes the stub above does.

    pyzotero 1.17 returns its own ``pyzotero.BibTeX`` (the source in
    ``.text``), and up to 1.16 a bibtexparser 1.x ``BibDatabase``. Handing
    the first to bibtexparser failed with "'BibTeX' object has no attribute
    'blocks'", and iterating the second with "'BibDatabase' object is not
    iterable". Either must reach the user as .bib text with every entry.
    """
    import pyzotero

    source = (
        "@inproceedings{yan2023,\n title = {FPDM},\n booktitle = {ICCV}\n}\n"
        "@article{smith2020,\n title = {Title},\n author = {Smith, J.}\n}\n"
    )
    if hasattr(pyzotero, "BibTeX"):
        returned = pyzotero.BibTeX(source)
    else:
        import bibtexparser

        returned = bibtexparser.loads(source)

    class _ParsedBibZotero(_BibZotero):
        def _render(self, kwargs):
            if kwargs.get("format") == "bibtex":
                return returned
            return super()._render(kwargs)

    fake = _ParsedBibZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.export_bibliography(
        item_keys=["ABCD1234", "EFGH5678"],
        export_format="bibtex",
        ctx=DummyContext(),
    )

    assert "Error" not in out
    assert "```bibtex" in out
    assert "@inproceedings{yan2023" in out
    assert "booktitle = {ICCV}" in out
    assert "@article{smith2020" in out


def test_export_bibliography_collection(monkeypatch):
    fake = _BibZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.export_bibliography(
        collection_key="COLL1234",
        export_format="bib",
        ctx=DummyContext(),
    )
    assert "Smith, J. (2020). Title. Journal." in out
    assert fake.last_kwargs.get("include") == "bib"


def test_export_bibliography_api_error(monkeypatch):
    class _ErrZot(FakeZotero):
        def items(self, **kwargs):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: _ErrZot())

    out = synthesis.export_bibliography(item_keys=["ABCD1234"], ctx=DummyContext())
    assert "Error rendering bibliography" in out
    # The remedy names both modes now that either can render.
    assert "local" in out.lower()


# ---------------------------------------------------------------------------
# export_bibliography — rendering works without web credentials (#371)
#
# The original fix for #371 concluded the local API had no citation engine and
# routed rendering through the web API, locking local-only users out. The real
# constraint is narrower: the local API rejects *Atom*, and `content=` implies
# Atom. Asking the JSON way (`include=bib`/`citation`, or `format=bibtex`)
# renders fine locally, verified against a live Zotero 7 local API.
# ---------------------------------------------------------------------------


class _AtomRejectingZotero(_BibZotero):
    """Local API stub: renders JSON requests, 501s on Atom ones like Zotero."""

    def _render(self, kwargs):
        if kwargs.get("content"):
            raise RuntimeError("Local API does not support Atom output")
        return super()._render(kwargs)


def test_export_bibliography_renders_in_local_only_mode(monkeypatch):
    """No web credentials at all → still renders, no error (#371)."""
    local = _AtomRejectingZotero()
    monkeypatch.setenv("ZOTERO_LOCAL", "true")
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: local)
    monkeypatch.setattr(zotero_client, "get_web_zotero_client", lambda: None)

    out = synthesis.export_bibliography(item_keys=["ABCD1234"], ctx=DummyContext())

    assert "Smith, J. (2020). Title. Journal." in out
    assert "Atom output" not in out
    assert "ZOTERO_API_KEY" not in out


@pytest.mark.parametrize("export_format", ["bib", "citation", "bibtex"])
def test_export_bibliography_never_requests_atom(monkeypatch, export_format):
    """No format may fall back to content=, which is what broke local mode."""
    local = _AtomRejectingZotero()
    monkeypatch.setenv("ZOTERO_LOCAL", "true")
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: local)
    monkeypatch.setattr(zotero_client, "get_web_zotero_client", lambda: None)

    out = synthesis.export_bibliography(
        item_keys=["ABCD1234"], export_format=export_format, ctx=DummyContext()
    )

    assert "content" not in (local.last_kwargs or {})
    assert "Atom output" not in out


def test_export_bibliography_local_only_bibtex_is_decoded(monkeypatch):
    """format=bibtex returns raw bytes; they must reach the user as text."""
    local = _AtomRejectingZotero()
    monkeypatch.setenv("ZOTERO_LOCAL", "true")
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: local)
    monkeypatch.setattr(zotero_client, "get_web_zotero_client", lambda: None)

    out = synthesis.export_bibliography(
        item_keys=["ABCD1234"], export_format="bibtex", ctx=DummyContext()
    )

    assert "@article{smith2020" in out
    # A bytes repr leaking through would show up as b'...' in the output.
    assert "b'" not in out


class _LooseItemKeyZotero(_AtomRejectingZotero):
    """Local API behaviour: an itemKey filter returns extras alongside the ask.

    Verified against a live Zotero local API — requesting one key came back
    with that item plus three unrelated ones, so the response cannot be
    treated as the selection. The web API filters correctly, so the client-side
    filter is a no-op there.
    """

    def items(self, **kwargs):
        self.last_kwargs = kwargs
        if kwargs.get("format") == "bibtex":
            return b"@article{smith2020, title={Title}}"
        include = kwargs.get("include")
        requested = (kwargs.get("itemKey") or "").split(",")
        rows = [{"key": "UNRELATED", include: "<div>Noise, N. (1999).</div>"}]
        rows += [{"key": k, include: f"<div>Wanted {k}</div>"} for k in requested]
        rows.append({"key": "ALSONOISE", include: "<div>More, M. (1998).</div>"})
        return rows

    top = items


def test_export_bibliography_item_keys_filters_out_api_extras(monkeypatch):
    """Only the requested keys are rendered, in the order asked for (#371)."""
    local = _LooseItemKeyZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: local)

    out = synthesis.export_bibliography(
        item_keys=["BBBB2222", "AAAA1111"], ctx=DummyContext()
    )

    numbered = [ln for ln in out.splitlines() if ln[:2] in ("1.", "2.", "3.")]
    assert len(numbered) == 2, f"extras leaked into the export: {numbered}"
    assert "Wanted BBBB2222" in numbered[0]
    assert "Wanted AAAA1111" in numbered[1]
    assert "Noise" not in out and "More, M." not in out


class _ChildrenFirstZotero(_AtomRejectingZotero):
    """Zotero's itemKey behaviour, as measured against the local API.

    ``/items`` answers with each requested item *and its children* (notes,
    attachments), cut off at ``limit``, so the children use up the page.
    ``/items/top`` answers with the requested top-level items only. Zotero's
    web API accepts at most 50 keys per itemKey filter.
    """

    def __init__(self):
        super().__init__()
        self.calls = []

    def _rows(self, kwargs, with_children):
        keys = [k for k in (kwargs.get("itemKey") or "").split(",") if k]
        if len(keys) > 50:
            raise RuntimeError("itemKey takes at most 50 keys")
        self.calls.append(len(keys))
        rows = []
        for k in keys:
            if with_children:
                rows += [{"key": f"{k}N{i}", "itemType": "note"} for i in range(2)]
            rows.append({"key": k})
        rows = rows[kwargs.get("start", 0):][: kwargs.get("limit", 25)]
        if kwargs.get("format") == "bibtex":
            return "".join(f"@article{{{r['key']},}}\n" for r in rows if "itemType" not in r).encode()
        include = kwargs.get("include")
        return [
            r if "itemType" in r else {**r, include: f"<div>Entry {r['key']}</div>"}
            for r in rows
        ]

    def items(self, **kwargs):
        return self._rows(kwargs, with_children=True)

    def top(self, **kwargs):
        return self._rows(kwargs, with_children=False)


@pytest.mark.parametrize("export_format", ["bib", "citation", "bibtex"])
def test_export_bibliography_item_keys_all_rendered_despite_children(
    monkeypatch, export_format
):
    """60 requested keys give 60 entries; children no longer crowd them out."""
    fake = _ChildrenFirstZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)
    keys = [f"K{i:07d}" for i in range(60)]

    out = synthesis.export_bibliography(
        item_keys=keys, export_format=export_format, ctx=DummyContext()
    )

    for k in keys:
        assert k in out, f"{k} missing from the export"
    if export_format != "bibtex":
        assert "60. " in out and "61. " not in out
        # Entries keep the caller's order across batches.
        assert out.index("K0000049") < out.index("K0000050")
    assert max(fake.calls) <= 50


def test_export_bibliography_library_wide_uses_top_level_items(monkeypatch):
    """Exporting the library skips attachments/notes, which render as blanks."""
    local = _AtomRejectingZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: local)

    synthesis.export_bibliography(ctx=DummyContext())

    assert local.last_kwargs.get("include") == "bib"


# ---------------------------------------------------------------------------
# export_bibliography — numbering skips rows that render to nothing
# ---------------------------------------------------------------------------


class _WrapperRowsZotero(_BibZotero):
    """Rows whose ``bib`` is non-empty HTML but holds no text.

    Zotero's API can answer with rows like these between real entries (the
    live case was a 12-item collection numbered 4, 5, 7, 9, …). They pass the
    "field is empty" filter and only turn empty once the HTML is stripped.
    """

    def _render(self, kwargs):
        if kwargs.get("include") == "bib":
            entry = '<div class="csl-entry">{}</div>'
            wrapper = '<div class="csl-bib-body"><div class="csl-entry"> </div></div>'
            return [
                {"key": "WRAP0001", "bib": wrapper},
                {"key": "ABCD1234", "bib": entry.format("Alpha, A. (2020). One.")},
                {"key": "WRAP0002", "bib": wrapper},
                {"key": "EFGH5678", "bib": entry.format("Beta, B. (2021). Two.")},
                {"key": "IJKL9012", "bib": entry.format("Gamma, C. (2022). Three.")},
            ]
        return super()._render(kwargs)


def test_export_bibliography_numbers_entries_without_gaps(monkeypatch):
    fake = _WrapperRowsZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.export_bibliography(collection_key="COLL1234", ctx=DummyContext())

    numbered = [line for line in out.splitlines() if line[:1].isdigit()]
    assert numbered == [
        "1. Alpha, A. (2020). One.",
        "2. Beta, B. (2021). Two.",
        "3. Gamma, C. (2022). Three.",
    ]


class _OnlyWrapperRowsZotero(_BibZotero):
    def _render(self, kwargs):
        if kwargs.get("include") == "bib":
            return [{"key": "WRAP0001", "bib": '<div class="csl-entry"> </div>'}]
        return super()._render(kwargs)


def test_export_bibliography_all_rows_empty_after_cleaning(monkeypatch):
    fake = _OnlyWrapperRowsZotero()
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: fake)

    out = synthesis.export_bibliography(collection_key="COLL1234", ctx=DummyContext())

    assert out == "No bibliography entries produced for collection COLL1234."


# ---------------------------------------------------------------------------
# export_bibliography: a collection/library larger than one page
# ---------------------------------------------------------------------------


class _BigCollectionZotero(_BibZotero):
    """191 top-level items, each with one child attachment, like a real library.

    ``/items`` returns children interleaved with their parents (so the first
    100 rows hold ~50 references); ``/items/top`` returns parents only. Both
    honour ``start`` and ``limit``.
    """

    N = 191

    def __init__(self):
        super().__init__()
        self.all_rows = []
        self.top_rows = []
        for i in range(self.N):
            parent = {"key": f"P{i:07d}", "bib": f"<div>Ref {i}.</div>", "citation": f"<span>(Ref {i})</span>"}
            child = {"key": f"C{i:07d}", "bib": "", "citation": ""}
            self.all_rows += [parent, child]
            self.top_rows.append(parent)

    def _slice(self, rows, kwargs):
        start = kwargs.get("start", 0)
        limit = kwargs.get("limit", 25)
        self.links = {"next": "..."} if start + limit < len(rows) else {}
        rows = rows[start : start + limit]
        if kwargs.get("format") == "bibtex":
            return "\n".join(
                f"@article{{{r['key']},\n  title = {{T}}\n}}" for r in rows
            ).encode()
        include = kwargs.get("include")
        return [{"key": r["key"], include: r[include]} for r in rows]

    def collection_items(self, key, **kwargs):
        return self._slice(self.all_rows, kwargs)

    def collection_items_top(self, key, **kwargs):
        return self._slice(self.top_rows, kwargs)

    def top(self, **kwargs):
        return self._slice(self.top_rows, kwargs)


@pytest.mark.parametrize("export_format", ["bib", "citation"])
@pytest.mark.parametrize("collection_key", ["COLL1234", None])
def test_export_bibliography_pages_through_whole_collection(
    monkeypatch, export_format, collection_key
):
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: _BigCollectionZotero())

    out = synthesis.export_bibliography(
        collection_key=collection_key, export_format=export_format, ctx=DummyContext()
    )

    numbered = [ln for ln in out.splitlines() if ln[:1].isdigit()]
    assert len(numbered) == _BigCollectionZotero.N


@pytest.mark.parametrize("collection_key", ["COLL1234", None])
def test_export_bibliography_bibtex_pages_through_whole_collection(
    monkeypatch, collection_key
):
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: _BigCollectionZotero())

    out = synthesis.export_bibliography(
        collection_key=collection_key, export_format="bibtex", ctx=DummyContext()
    )

    assert out.count("@article{") == _BigCollectionZotero.N


def test_export_bibliography_large_export_carries_size_warning(monkeypatch):
    """A whole-library export is uncapped now, so a big one says how big."""
    monkeypatch.setattr(zotero_client, "get_zotero_client", lambda: _BigCollectionZotero())
    monkeypatch.setattr(_BigCollectionZotero, "N", 600)

    out = synthesis.export_bibliography(
        collection_key="COLL1234", export_format="bibtex", ctx=DummyContext()
    )

    assert out.startswith("*Response size:")
    assert "item_keys or collection_key" in out.splitlines()[0]
